"""LOSO-honest accuracy aggregator — reproduces the paper's Tables 1 and 2.

For each held-out subject, the calibration produced by `movalytics loso` on
the other eight subjects is applied to that subject's trials; per-trial metrics
are then pooled. One pass over all cameras feeds both tables:

* **Table 1** (matched envelope): single oblique camera (`Cam1`), non-jumping
  activities (walking + squats + sit-to-stand), pooled per `(joint, dof)`.
  This is the OpenCap-Monocular-comparable headline.
* **Table 2** (per-activity): all five cameras pooled, broken out per
  `(joint, dof, activity)`.

Pipeline per trial:

1. Look up each clinical DOF's predicted angle using the fold's calibration
   (axes + sign + weights + offset).
2. Low-pass filter both predicted and reference at 6 Hz.
3. Fit one pooled lag across the sync DOFs (bilateral knee + hip + ankle
   flexion). The lag captures the operator's video/mocap trigger jitter,
   constant within a trial but varying across trials. The SAME pooled lag is
   used for both tables, so they are derived by one method and reconcile.
4. Reject frame-level jitter spikes on the predicted signal.
5. Compute per-trial MAE / cMAE / RMSE / cRMSE / r against the reference under
   the lag, on the kept frames; centred metrics remove each trial's own bias
   before averaging.

Per-DOF (or per-DOF-per-activity) metrics pool the per-trial values with
sample-weighted aggregation. Pearson r is the mean of per-trial r (never
pooled). The ground-truth range of motion per group is reported so that r on
small-signal channels (range < 15 deg) can be flagged unreliable.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from movalytics.validation.bundle import Bundle, activity_for
from movalytics.kinematics.decompose import (
    decompose_custom_axes,
    decompose_swing_twist,
)
from movalytics.signals.filter import lowpass
from movalytics.mapping import Mapping, _from_json


SPIKE_THRESH_DEG = 8.0
SYNC_DOFS = (   # high-amplitude DOFs for pooled per-trial lag fit
    ("knee_R", "flexion"), ("knee_L", "flexion"),
    ("hip_R",  "flexion"), ("hip_L",  "flexion"),
    ("ankle_R","flexion"), ("ankle_L","flexion"),
)

# Joints reported on. Wrist is excluded (no GT in the OpenCap cohort).
KEEP_JOINTS = (
    "knee_R", "knee_L", "hip_R", "hip_L",
    "ankle_R", "ankle_L", "shoulder_R", "shoulder_L",
    "elbow_R", "elbow_L", "trunk", "pelvis",
)

# Table 1 matched envelope: single oblique camera + non-jumping activities.
MATCHED_CAMERA = "Cam1"
JUMP_ACTIVITIES = ("drop_jump",)

# Below this ground-truth range of motion the correlation coefficient is
# statistically unreliable (small-signal): r is flagged `low_signal` and shown
# greyed/daggered in the paper. The error metrics (MAE/RMSE) are unaffected.
LOW_SIGNAL_GT_RANGE_DEG = 15.0


def apply_dof_calibration(q_raw: np.ndarray, dof) -> np.ndarray:
    """Project a (T, 3) raw decomposition into the clinical angle.

    Vector form (matrix-Phase-3): `PRED = sign · (q_raw @ weights) + offset`.
    Legacy scalar form: `PRED = scale · sign · q_raw[component_index] + offset`.
    The vector form takes priority when present.
    """
    if dof.weights is not None:
        w = np.asarray(dof.weights, dtype=float)
        return dof.sign * (q_raw @ w) + dof.offset
    return dof.scale * dof.sign * q_raw[:, dof.component_index] + dof.offset


def best_lag_pooled(channels: list[tuple[np.ndarray, np.ndarray]],
                    max_lag: int = 100, fine: float = 0.1) -> float:
    """One lag (in frames) minimising pooled centred RMSE across channels.

    `channels` is a list of (pred_smoothed, gt_smoothed) tuples on the
    same frame grid. Searches integer lags in `[-max_lag, +max_lag]`,
    then refines to `fine`-grained sub-frame resolution around the best
    integer lag.
    """
    n = len(channels[0][0])
    x = np.arange(n, dtype=float)

    def crmse_pooled(L: float) -> float:
        total_ssq = 0.0
        total_n = 0
        for pc, gt in channels:
            if L == 0:
                g = gt
            else:
                xq = x + L
                inside = (xq >= 0) & (xq <= n - 1)
                g = np.full(n, np.nan)
                if inside.any():
                    g[inside] = np.interp(xq[inside], x, gt)
            m = np.isfinite(pc) & np.isfinite(g)
            if m.sum() < 50:
                continue
            r = pc[m] - g[m]
            c = r - r.mean()
            total_ssq += float(np.sum(c ** 2))
            total_n += int(m.sum())
        if total_n == 0:
            return np.inf
        return float(np.sqrt(total_ssq / total_n))

    b = 0
    bc = crmse_pooled(0)
    for L in range(-max_lag, max_lag + 1):
        c = crmse_pooled(L)
        if c < bc:
            bc, b = c, L
    bf = b
    for s in np.arange(b - 1.0, b + 1.0 + fine, fine):
        c = crmse_pooled(float(s))
        if c < bc:
            bc, bf = c, float(s)
    return bf


def spike_mask(raw_signal: np.ndarray, smoothed: np.ndarray,
               thresh_deg: float = SPIKE_THRESH_DEG) -> np.ndarray | None:
    """Flag frames whose raw value differs from its smoothed version by > thresh.

    Returns a boolean mask the size of `raw_signal`; True = KEEP.
    """
    if raw_signal is None or smoothed is None:
        return None
    valid = np.isfinite(raw_signal) & np.isfinite(smoothed)
    diff = np.full_like(raw_signal, np.inf)
    diff[valid] = np.abs(raw_signal[valid] - smoothed[valid])
    return (diff <= thresh_deg) & valid


def per_trial_metrics(pred_cal: np.ndarray, gt: np.ndarray, lag: float,
                      keep_mask: np.ndarray | None = None) -> dict | None:
    """Compute per-trial pooled metrics after lag shift + spike mask.

    Returns None if fewer than 50 frames remain after masking. `gt_min`/`gt_max`
    are the reference extrema on the kept frames; `pool_dof` averages their
    per-trial difference into the within-trial range of motion.
    """
    n = len(pred_cal)
    if lag == 0:
        g = gt
    else:
        x = np.arange(n, dtype=float)
        xq = x + lag
        inside = (xq >= 0) & (xq <= n - 1)
        g = np.full(n, np.nan)
        if inside.any():
            g[inside] = np.interp(xq[inside], x, gt)
    m = np.isfinite(pred_cal) & np.isfinite(g)
    if keep_mask is not None:
        m &= keep_mask
    if m.sum() < 50:
        return None
    p = pred_cal[m]
    gg = g[m]
    res = p - gg
    bias = float(res.mean())
    cen = res - bias
    return {
        "mae":    float(np.mean(np.abs(res))),
        "cmae":   float(np.mean(np.abs(cen))),
        "rmse":   float(np.sqrt(np.mean(res ** 2))),
        "crmse":  float(np.sqrt(np.mean(cen ** 2))),
        "bias":   bias,
        "r":      (float(np.corrcoef(p, gg)[0, 1])
                   if (p.std() > 0 and gg.std() > 0) else float("nan")),
        "n":      int(m.sum()),
        "gt_min": float(gg.min()),
        "gt_max": float(gg.max()),
    }


def pool_metric(trial_vals: list[dict], metric_key: str) -> float | None:
    """Sample-weighted pooled metric across per-trial values.

    For RMSE-family metrics the pooling combines sum-of-squares; for MAE
    and other linear metrics it's the weighted mean.
    """
    vals = [(t[metric_key], t["n"]) for t in trial_vals
            if t[metric_key] is not None and np.isfinite(t[metric_key])]
    if not vals:
        return None
    if metric_key in ("rmse", "crmse"):
        ssq = sum(v ** 2 * n for v, n in vals)
        ntot = sum(n for _, n in vals)
        return float(np.sqrt(ssq / ntot))
    wsum = sum(v * n for v, n in vals)
    ntot = sum(n for _, n in vals)
    return float(wsum / ntot)


def pool_dof(trial_vals: list[dict]) -> dict:
    """Pool a list of per-trial metric dicts into one (joint, dof[, activity])
    block: sample-weighted errors, mean per-trial r, GT range, and the
    low-signal flag (GT range < LOW_SIGNAL_GT_RANGE_DEG).

    GT range is the MEAN per-trial range of motion — `mean(gt_max - gt_min)`
    over the trials — not the pooled max-min across trials. Pooling max-min
    would conflate the within-trial signal amplitude (what makes the per-trial
    r reliable or not) with cross-subject baseline offsets, inflating it
    several-fold and failing to flag genuinely small-signal channels.
    """
    gt_range = float(np.mean([t["gt_max"] - t["gt_min"] for t in trial_vals]))
    finite_r = [t["r"] for t in trial_vals if np.isfinite(t["r"])]
    return {
        "n_trials":       len(trial_vals),
        "MAE":            round(pool_metric(trial_vals, "mae"), 2),
        "cMAE":           round(pool_metric(trial_vals, "cmae"), 2),
        "RMSE":           round(pool_metric(trial_vals, "rmse"), 2),
        "cRMSE":          round(pool_metric(trial_vals, "crmse"), 2),
        "r_mean":         round(float(np.mean(finite_r)), 3) if finite_r else None,
        "gt_range":       round(float(gt_range), 1),
        "low_signal":     bool(gt_range < LOW_SIGNAL_GT_RANGE_DEG),
        "frac_kept_mean": round(float(np.mean(
            [t["frac_kept"] for t in trial_vals])), 3),
        "trial_lag_mean": round(float(np.mean(
            [t["trial_lag"] for t in trial_vals])), 2),
    }


def bootstrap_ci(values: list[float], n_boot: int = 20000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float] | None:
    """Percentile bootstrap CI for the mean of per-subject values.

    Resample the SUBJECTS (the independent unit) with replacement, so the
    interval reflects between-subject sampling variability — not the frame
    count, which would give an artificially tight interval (pseudo-replication).
    Deterministic for a given seed. Returns (low, high) to 2 dp, or None if
    fewer than two values. Used for the §3.5 "same accuracy as OpenCap" CI.
    """
    if len(values) < 2:
        return None
    # Sort so the result is independent of input order (the upper bound here
    # sits on a 2-dp rounding boundary, ~5.225°, so order/seed would otherwise
    # flip it 5.22/5.23). Fixed seed -> one reproducible interval; the MC noise
    # is in the last digit only and never moves the 4.8° containment.
    rng = np.random.default_rng(seed)
    vals = np.sort(np.asarray(values, dtype=float))
    means = np.array([rng.choice(vals, vals.size, replace=True).mean()
                      for _ in range(n_boot)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return round(float(lo), 2), round(float(hi), 2)


def _trial_dof_data(bundle: Bundle, sub: int, seq: str, camera: str,
                    mapping: Mapping,
                    fps: float = 100.0) -> dict[tuple[str, str], dict]:
    """For one (subject, sequence, camera), return per-(joint, dof) signal data.

    Iterates joints once via the bundle, decomposes each rotation
    matrix sequence into clinical-angle components, applies the per-DOF
    calibration, and 6 Hz low-pass filters both predicted and reference.
    """
    out: dict[tuple[str, str], dict] = {}
    # Pull all joints' rotations for this trial in one shot.
    pred_iter = bundle.iter_pred_matrices(
        subject_filter={sub}, camera=camera,
    )
    pred_by_joint: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for _trial_key, _sub, _seq, joint, (frames, mats) in pred_iter:
        if _seq != seq or joint not in KEEP_JOINTS or joint not in mapping.joints:
            continue
        pred_by_joint[joint] = (frames, mats)

    # GT for this trial only.
    gt_index = bundle.load_gt_per_trial(subject_filter={sub})
    gt_for_trial = gt_index.get((sub, seq), {})

    for joint_name in KEEP_JOINTS:
        pair = pred_by_joint.get(joint_name)
        if pair is None:
            continue
        f_p, mats = pair
        jm = mapping.joints.get(joint_name)
        if jm is None:
            continue
        finite = ~np.isnan(mats).any(axis=(1, 2))
        if not finite.any():
            continue
        R_clean = mats[finite]
        if jm.axes is not None:
            e1, e2, e3 = (np.asarray(a, dtype=float) for a in jm.axes)
            # Decode with the SAME decomposition the table was fit with
            #; mixing swing-twist axes with a Cardan decode yields
            # garbage angles — matches extract.py's per-joint branch.
            if jm.decomposition == "swing_twist":
                q_rad = decompose_swing_twist(R_clean, e1, e2, e3)
            else:
                q_rad = decompose_custom_axes(R_clean, e1, e2, e3)
        else:
            q_rad = Rotation.from_matrix(R_clean).as_euler(jm.order)
        q_deg = np.full((len(mats), 3), np.nan)
        q_deg[finite] = np.degrees(q_rad)

        for dof in jm.dofs:
            if dof.informational or dof.source == "com_yaw":
                continue
            pred_raw = apply_dof_calibration(q_deg, dof)
            pred_smoothed = lowpass(pred_raw, fps)
            gt_pair = gt_for_trial.get((joint_name, dof.name))
            if gt_pair is None:
                continue
            f_g, gt = gt_pair
            gt_smoothed = lowpass(gt.astype(float), fps)
            common = np.intersect1d(f_p, f_g)
            if len(common) < 50:
                continue
            ip = np.searchsorted(f_p, common)
            ig = np.searchsorted(f_g, common)
            out[(joint_name, dof.name)] = {
                "pred_raw":      pred_raw[ip],
                "pred_smoothed": pred_smoothed[ip],
                "gt_smoothed":   gt_smoothed[ig],
            }
    return out


def validate(bundle: Bundle,
             loso_report: dict,
             matched_camera: str = MATCHED_CAMERA,
             ) -> dict:
    """Run the LOSO-honest aggregator and return both paper tables.

    One pass over every camera collects per-trial metrics keyed by
    `(joint, dof, camera, activity)` under one pooled-flexion lag per trial.
    Both tables are sliced from that single collection so they are derived by
    the same method:

    * `table1` — matched envelope (`matched_camera`, non-jumping), per
      `(joint, dof)`. Reproduces the 4.94 deg / 3.22 deg / r 0.658 headline.
    * `table2` — all cameras, per `(joint, dof)` then per activity.

    Each block carries MAE / cMAE / RMSE / cRMSE / r_mean / gt_range /
    low_signal / n_trials. Returns
    ``{"table1": ..., "table2": ..., "matched_camera": ...,
       "low_signal_gt_range_deg": ...}``.
    """
    folds = loso_report.get("folds", {})
    if not folds:
        raise ValueError("loso report has no 'folds' entry")

    fold_mappings: dict[int, Mapping] = {}
    for sub_str, payload in folds.items():
        m_dict = {
            "method": payload.get("method", "movalytics-v1"),
            "fit_source": payload.get("fit_source", ""),
            "fit_date":   payload.get("fit_date", ""),
            "joints":     payload["joints"],
        }
        fold_mappings[int(sub_str)] = _from_json(m_dict)
    print(f"[validate] loaded {len(fold_mappings)} fold mappings", flush=True)

    # (joint, dof, camera, activity) -> list of per-trial metric dicts
    by_key: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    total_kept = 0
    total_dropped = 0
    n_done = 0

    trials_index = bundle.trials(camera=None)  # ALL cameras (Table 2 pools them)
    for sub in sorted(fold_mappings.keys()):
        mapping = fold_mappings[sub]
        subj_trials = trials_index[trials_index["subject_id"] == sub]
        ho_n = 0
        for _, row in subj_trials.iterrows():
            seq = row["sequence_id"]
            cam = row["camera"]
            act = activity_for(seq)
            dof_data = _trial_dof_data(bundle, sub, seq, cam, mapping,
                                       fps=row["fps"])
            if not dof_data:
                continue

            sync_channels = [
                (dof_data[k]["pred_smoothed"], dof_data[k]["gt_smoothed"])
                for k in SYNC_DOFS if k in dof_data
            ]
            if not sync_channels:
                continue
            trial_lag = best_lag_pooled(sync_channels)

            for (joint, dof_name), d in dof_data.items():
                keep = spike_mask(d["pred_raw"], d["pred_smoothed"])
                n_keep = int(np.sum(keep)) if keep is not None else len(d["pred_smoothed"])
                n_total = len(d["pred_smoothed"])
                total_kept += n_keep
                total_dropped += (n_total - n_keep)
                m = per_trial_metrics(d["pred_smoothed"], d["gt_smoothed"],
                                      trial_lag, keep_mask=keep)
                if m is None:
                    continue
                m["trial_lag"] = trial_lag
                m["frac_kept"] = (n_keep / n_total) if n_total > 0 else 0.0
                m["subject"] = sub
                by_key[(joint, dof_name, cam, act)].append(m)
            n_done += 1
            ho_n += 1
        print(f"[validate]   fold s={sub}: {ho_n} trials (all cameras)", flush=True)

    total_frames = total_kept + total_dropped
    pct_kept = 100.0 * total_kept / total_frames if total_frames else 0.0
    print(f"[validate] done; total {n_done} trials, "
          f"frame filter: {pct_kept:.2f}% kept "
          f"({100 - pct_kept:.2f}% dropped, thresh={SPIKE_THRESH_DEG}°)",
          flush=True)

    # Table 1: matched envelope (one camera, non-jumping), per (joint, dof).
    t1_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for (joint, dof, cam, act), vals in by_key.items():
        if cam == matched_camera and act not in JUMP_ACTIVITIES:
            t1_groups[(joint, dof)].extend(vals)
    table1 = {f"{j}/{d}": pool_dof(v) for (j, d), v in sorted(t1_groups.items()) if v}

    # Table 2: all cameras, per (joint, dof) then per activity.
    t2_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for (joint, dof, cam, act), vals in by_key.items():
        t2_groups[(joint, dof, act)].extend(vals)
    table2: dict[str, dict] = defaultdict(dict)
    for (j, d, act), vals in sorted(t2_groups.items()):
        if vals:
            table2[f"{j}/{d}"][act] = pool_dof(vals)

    # Per-held-out-subject matched-15 MAE + bootstrap CI (§3.5 same-accuracy
    # argument). The subject is the independent unit, so the matched envelope is
    # grouped (subject, joint, dof), pooled per DOF, then averaged over the 15.
    matched_15 = [tuple(k.split("/")) for k in OPENCAP_15]
    by_sub_dof: dict[tuple, list[dict]] = defaultdict(list)
    for (joint, dof, cam, act), vals in by_key.items():
        if cam == matched_camera and act not in JUMP_ACTIVITIES:
            for m in vals:
                by_sub_dof[(m["subject"], joint, dof)].append(m)
    per_subject_mae: dict[int, float] = {}
    for sub in sorted({s for (s, _, _) in by_sub_dof}):
        maes = [pool_dof(by_sub_dof[(sub, j, d)])["MAE"]
                for (j, d) in matched_15 if by_sub_dof.get((sub, j, d))]
        if maes:
            per_subject_mae[sub] = round(float(np.mean(maes)), 2)
    ci = bootstrap_ci(list(per_subject_mae.values()))

    return {
        "matched_camera": matched_camera,
        "low_signal_gt_range_deg": LOW_SIGNAL_GT_RANGE_DEG,
        "per_subject_matched_mae": per_subject_mae,
        "matched_mae_bootstrap_ci95": ci,
        "table1": table1,
        "table2": dict(table2),
    }


# --- summary printer ---------------------------------------------------------

OPENCAP_15 = (
    "ankle_L/flexion",   "ankle_R/flexion",
    "knee_L/flexion",    "knee_R/flexion",
    "hip_L/flexion",     "hip_R/flexion",
    "hip_L/adduction",   "hip_R/adduction",
    "hip_L/rotation",    "hip_R/rotation",
    "pelvis/flexion",    "pelvis/adduction",
    "trunk/flexion",     "trunk/adduction", "trunk/rotation",
)
SHOULDERS_6 = (
    "shoulder_L/flexion",   "shoulder_R/flexion",
    "shoulder_L/adduction", "shoulder_R/adduction",
    "shoulder_L/rotation",  "shoulder_R/rotation",
)
ELBOWS_2 = ("elbow_L/flexion", "elbow_R/flexion")
ANKLE_INV_EV_2 = ("ankle_L/adduction", "ankle_R/adduction")
ACTIVITIES = ("walking", "drop_jump", "squats", "sit_to_stand")


def _r_str(block: dict) -> str:
    """Pearson r, daggered when the GT range flags it unreliable."""
    if block.get("r_mean") is None:
        return "  n/a"
    return f"{block['r_mean']:+.2f}" + ("†" if block.get("low_signal") else " ")


def _print_tables(result: dict) -> None:
    table1, table2 = result["table1"], result["table2"]

    print()
    print("=" * 92)
    print(f"Table 1 — matched envelope ({result['matched_camera']}, non-jumping), per DOF")
    print("=" * 92)
    print(f"{'DOF':<24} {'n':>4} {'MAE':>7} {'cMAE':>7} {'RMSE':>7} {'r':>7} {'GTrange':>8}")
    print("-" * 92)
    for k in OPENCAP_15 + SHOULDERS_6 + ELBOWS_2 + ANKLE_INV_EV_2:
        if k not in table1:
            continue
        d = table1[k]
        print(f"{k:<24} {d['n_trials']:>4} {d['MAE']:>6.2f}° {d['cMAE']:>6.2f}° "
              f"{d['RMSE']:>6.2f}° {_r_str(d):>7} {d['gt_range']:>7.1f}°")
    m15 = [table1[k]['MAE']    for k in OPENCAP_15 if k in table1]
    c15 = [table1[k]['cMAE']   for k in OPENCAP_15 if k in table1]
    r15 = [table1[k]['r_mean'] for k in OPENCAP_15
           if k in table1 and table1[k]['r_mean'] is not None]
    if m15:
        print("-" * 92)
        print(f"matched-15 mean (OpenCap-comparable):  MAE={sum(m15)/len(m15):.2f}°  "
              f"cMAE={sum(c15)/len(c15):.2f}°  r={sum(r15)/len(r15):+.3f}")
    all_keys = OPENCAP_15 + SHOULDERS_6 + ELBOWS_2 + ANKLE_INV_EV_2
    m_all = [table1[k]['MAE']    for k in all_keys if k in table1]
    c_all = [table1[k]['cMAE']   for k in all_keys if k in table1]
    r_all = [table1[k]['r_mean'] for k in all_keys
             if k in table1 and table1[k]['r_mean'] is not None]
    if m_all:
        print(f"{len(m_all)}-DOF mean (all extracted):           "
              f"MAE={sum(m_all)/len(m_all):.2f}°  cMAE={sum(c_all)/len(c_all):.2f}°  "
              f"r={sum(r_all)/len(r_all):+.3f}")
    ps = result.get("per_subject_matched_mae") or {}
    ci = result.get("matched_mae_bootstrap_ci95")
    if ps:
        vals = sorted(ps.values())
        print(f"per-subject matched-15 MAE: {vals[0]:.2f}–{vals[-1]:.2f}° "
              f"(n={len(vals)} subjects)" + (
                  f"; subject-bootstrap 95% CI [{ci[0]:.2f}, {ci[1]:.2f}]°" if ci else ""))

    print()
    print("=" * 92)
    print("Table 2 — all cameras pooled, per DOF × activity   (r† = GT range < "
          f"{result['low_signal_gt_range_deg']:.0f}°, unreliable)")
    print("=" * 92)
    print(f"{'DOF':<22} " + " ".join(f"{a[:9]:>18}" for a in ACTIVITIES))
    print("-" * 92)
    for k in OPENCAP_15 + SHOULDERS_6 + ELBOWS_2 + ANKLE_INV_EV_2:
        if k not in table2:
            continue
        cells = []
        for act in ACTIVITIES:
            b = table2[k].get(act)
            cells.append("—".rjust(18) if b is None
                         else f"{_r_str(b)}/{b['RMSE']:.1f}/{b['MAE']:.1f}".rjust(18))
        print(f"{k:<22} " + " ".join(cells))
    print("-" * 92)
    print("cells: r / RMSE° / MAE°")


# --- CLI ---------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movalytics.validate")
    parser.add_argument("bundle", type=Path,
                        help="path to the local validation bundle.")
    parser.add_argument("loso_report", type=Path,
                        help="path to the LOSO orchestrator output JSON.")
    parser.add_argument("--matched-camera", default=MATCHED_CAMERA,
                        help=f"oblique camera for Table 1 (default: {MATCHED_CAMERA}). "
                             "Table 2 always pools all cameras.")
    parser.add_argument("--output", type=Path,
                        default=Path("validation_tables.json"),
                        help="output JSON path (Table 1 + Table 2).")
    args = parser.parse_args(argv)

    bundle = Bundle.open(args.bundle)
    loso_report = json.loads(args.loso_report.read_text())
    result = validate(bundle, loso_report, matched_camera=args.matched_camera)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(f"[validate] wrote {args.output}", flush=True)
    _print_tables(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
