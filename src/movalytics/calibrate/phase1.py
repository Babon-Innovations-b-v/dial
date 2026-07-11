"""Phase 1 (paper §2.3): axis ordering, component index, and per-side sign.

For every (joint, side) pair, picks the configuration that maximises
the per-joint summed Pearson r against the reference. Discrete search
over:

  - 6 axis orderings (`xyz`, `xzy`, `yxz`, `yzx`, `zxy`, `zyx`),
  - 6 permutations of (flexion, rotation, adduction) onto the three
    component indices (0, 1, 2),
  - 4 bilateral sign combinations (sign of each non-flexion DOF on the
    L/R sides; flexion sign is fixed once globally).

The winning configuration is written into the calibration table
alongside the per-joint axes refined in Phase 2 and the per-DOF
weights and offset fit in Phase 3.
"""
from __future__ import annotations

import itertools as _itertools

import numpy as np
from scipy import stats
from scipy.spatial.transform import Rotation

from movalytics.validation.bundle import joint_base
from movalytics.calibrate.lag import apply_lag, trial_lag_knee


# Tait-Bryan (3 distinct axes) + proper-Euler (repeated outer axis). The
# proper-Euler set lets a ball joint (shoulder) pick a gimbal-free order so 90°
# abduction is mid-range, not at the Tait-Bryan middle-axis lock.
# scipy `as_euler` and `decompose_custom_axes` both handle these orders.
_CARDAN_ORDERS = ("zxy", "zyx", "xyz", "xzy", "yxz", "yzx",
                  "xyx", "xzx", "yxy", "yzy", "zxz", "zyz")
_DOF_NAMES = ("flexion", "rotation", "adduction")

# swing-twist replaces Cardan as the one decomposition for every joint.
from movalytics.kinematics.decompose import decompose_swing_twist  # noqa: E402

_EYE = np.eye(3)


def _swing_frame(order: str):
    """(twist axis, swing axis 1, swing axis 2) for the swing-twist decode.

    Keyed by the order's first axis = the twist (bone long) axis; the two body
    axes perpendicular to it span the swing plane. Orders sharing a first axis
    collapse to the same frame, so the Phase-1 order loop effectively searches
    the three twist-axis candidates. The `order` string is retained on the
    table for provenance only (the extractor ignores it for swing-twist).
    """
    t = "xyz".index(order[0])
    return _EYE[t], _EYE[(t + 1) % 3], _EYE[(t + 2) % 3]
_DOF_PERMS = list(_itertools.permutations(_DOF_NAMES))

# Joints fit by the calibration; duplicated here from core.py so this
# module is self-contained and the closure-free `_score_trial` can be
# called via ProcessPoolExecutor.
_CALIBRATION_JOINTS = (
    "hip_R", "hip_L",
    "trunk",
    "pelvis",
    "shoulder_R", "shoulder_L",
    "knee_R", "knee_L",
    "elbow_R", "elbow_L",
    "ankle_R", "ankle_L",
)


def _score_trial(
    joints_data: dict,
    gt_for_trial: dict,
    trial_stats: dict,
) -> int:
    """Score one trial under all 6 Cardan orders × 3 output indices × 2 signs.

    `trial_stats[(joint, dof, order, idx, sign)]` accumulates
    (mean_r, mean_bias) cells. `_pick_table` then picks the per-joint
    `(order, perm, signs)` combo that maximises summed r across DOFs.
    """
    if not joints_data:
        return 0
    lag = trial_lag_knee(joints_data, gt_for_trial)
    n = 0
    for joint, (frames, mats) in joints_data.items():
        if joint not in _CALIBRATION_JOINTS:
            continue
        finite = ~np.isnan(mats).any(axis=(1, 2))
        dets = np.full(len(mats), np.nan)
        if finite.any():
            dets[finite] = np.linalg.det(mats[finite])
        valid = finite & np.isfinite(dets) & (dets > 0.5)
        if not valid.any():
            continue
        R_clean = mats[valid]
        for order in _CARDAN_ORDERS:
            q_clean = np.degrees(decompose_swing_twist(R_clean, *_swing_frame(order)))
            q_deg = np.full((len(mats), 3), np.nan)
            q_deg[valid] = q_clean
            for idx in range(3):
                pred_full = q_deg[..., idx]
                for dof_name in _DOF_NAMES:
                    gt_pair = gt_for_trial.get((joint, dof_name))
                    if gt_pair is None:
                        continue
                    f_gt, v_gt = gt_pair
                    common = np.intersect1d(frames, f_gt)
                    if len(common) < 5:
                        continue
                    idx_p = np.searchsorted(frames, common)
                    idx_g = np.searchsorted(f_gt, common)
                    pred = pred_full[idx_p]
                    gt = v_gt[idx_g]
                    pred_a, gt_a = apply_lag(pred, gt, lag)
                    valid_pair = ~np.isnan(pred_a) & ~np.isnan(gt_a)
                    if valid_pair.sum() < 5:
                        continue
                    pred_v = pred_a[valid_pair]; gt_v = gt_a[valid_pair]
                    if pred_v.std() == 0 or gt_v.std() == 0:
                        continue
                    for sign in (+1, -1):
                        signed = sign * pred_v
                        try:
                            r_val, _ = stats.pearsonr(signed, gt_v)
                        except Exception:
                            continue
                        bias = float(np.mean(signed - gt_v))
                        trial_stats[(joint, dof_name, order, idx, sign)].append(
                            (float(r_val), bias))
            n += 1
    return n


def _pick_table(trial_stats: dict) -> tuple[dict, float]:
    """Per joint_base, search (order × idx-permutation × bilateral signs).

    Returns `picks_per_base[joint_base] = (order, perm, picks_dict)`
    where `picks_dict[(side, dof_name)] = {idx, sign, mean_r, mean_bias}`.
    Bilateral joints share `(order, perm)`; only signs flip per side.
    """
    agg = {key: (float(np.nanmean([p[0] for p in pairs])),
                 float(np.nanmean([p[1] for p in pairs])))
           for key, pairs in trial_stats.items()}
    bases = sorted({joint_base(j) for (j, _, _, _, _) in agg})
    picks_per_base: dict = {}
    total_r = 0.0
    for base in bases:
        sides = sorted({j for (j, _, _, _, _) in agg if joint_base(j) == base})
        is_bilateral = len(sides) == 2
        best_score, best_config = -np.inf, None
        for order in _CARDAN_ORDERS:
            for perm in _DOF_PERMS:
                config_score = 0.0
                config_picks: dict = {}
                # Per-DOF pick — DOFs without GT contribute nothing to the
                # score and are absent from `config_picks` (treated as
                # informational at JSON-write time). 1-DOF joints (knee,
                # elbow) and 2-DOF joints (ankle) thus participate in the
                # search instead of being silently dropped.
                for idx, dof_name in enumerate(perm):
                    if is_bilateral:
                        sL, sR = sides
                        best_dof, best_dof_pick = -np.inf, None
                        for sign_L in (+1, -1):
                            for sign_R in (+1, -1):
                                vL = agg.get((sL, dof_name, order, idx, sign_L))
                                vR = agg.get((sR, dof_name, order, idx, sign_R))
                                if vL is None or vR is None:
                                    continue
                                score = (vL[0] + vR[0]) / 2
                                if score > best_dof:
                                    best_dof = score
                                    best_dof_pick = {
                                        sL: {"idx": idx, "sign": sign_L,
                                             "mean_r": vL[0], "mean_bias": vL[1]},
                                        sR: {"idx": idx, "sign": sign_R,
                                             "mean_r": vR[0], "mean_bias": vR[1]},
                                    }
                        if best_dof_pick is None:
                            continue  # no GT for this DOF; skip
                        config_score += best_dof
                        config_picks.update(
                            {(s, dof_name): f for s, f in best_dof_pick.items()}
                        )
                    else:
                        side = sides[0]
                        best_dof, best_dof_pick = -np.inf, None
                        for sign in (+1, -1):
                            v = agg.get((side, dof_name, order, idx, sign))
                            if v is None:
                                continue
                            if v[0] > best_dof:
                                best_dof = v[0]
                                best_dof_pick = {side: {"idx": idx, "sign": sign,
                                                        "mean_r": v[0], "mean_bias": v[1]}}
                        if best_dof_pick is None:
                            continue
                        config_score += best_dof
                        config_picks.update(
                            {(s, dof_name): f for s, f in best_dof_pick.items()}
                        )
                if config_picks and config_score > best_score:
                    best_score = config_score
                    best_config = (order, perm, config_picks)
        if best_config is not None and np.isfinite(best_score):
            picks_per_base[base] = best_config
            total_r += best_score
    return picks_per_base, total_r
