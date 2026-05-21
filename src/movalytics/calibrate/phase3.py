"""Phase 3 (paper §2.3): weights and offset per (joint, clinical joint angle).

Produces the two corrections described in Step 3 of the extraction
(paper §2.2): the rest-pose offset δ and the three amplitude weights
(w₁, w₂, w₃). Per (joint base, clinical DOF), the linear projection

    PRED = sign · (w₁·c₀ + w₂·c₁ + w₃·c₂) + δ

is fit by ordinary least squares against the reference. The offset δ
is fixed to its documented geometric value for joints whose rest pose
nearly coincides with the clinical neutral (knee, elbow, ankle), and
learned alongside the weights otherwise (hip, shoulder, trunk,
pelvis).

Bilateral joints share a single set of weights and offset; the per-
side sign from Phase 1 is multiplied into the three magnitudes
(c₀, c₁, c₂) before the OLS, so the L+R data pools into a single fit.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import stats
from scipy.spatial.transform import Rotation

from movalytics.validation.bundle import joint_base
from movalytics.calibrate.lag import apply_lag
from movalytics.kinematics.decompose import decompose_custom_axes
from movalytics.offsets import documented_offset
from movalytics.signals.filter import lowpass


_GEOM_LOCKED_OFFSETS: dict[tuple[str, str], float] = {
    ("knee_R",  "flexion"): 0.0,
    ("knee_L",  "flexion"): 0.0,
    ("elbow_R", "flexion"): 29.7,
    ("elbow_L", "flexion"): 29.7,
    # Ankle dropped after v13 LOSO showed it regressed RMSE by ~0.8-1.0°
    # bilaterally — bilateral pool of L+R ankle pairs doesn't behave like
    # the per-side A2 test predicted. Matrix Phase 3 wants a different
    # ankle offset than 0° and the lock was fighting it. Leave ankle to
    # free OLS.
}


def _phase3_linear_fit(
    refined_picks: dict,
    axes_per_side: dict[str, list[list[float]]],
    joint_cache: dict[str, list[tuple]],
) -> tuple[
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
    dict[tuple[str, str], tuple[float, float, float]],
]:
    """Per (joint base, DOF), fit a 3-weight linear map + 1-scalar offset.

    Replaces v9's per-DOF scalar OLS with a per-DOF matrix-form OLS:

        gt_dof  =  w0 · c0  +  w1 · c1  +  w2 · c2  +  offset

    where (c0, c1, c2) is the full Cardan output of the joint at the
    Phase-2 axes. Captures cross-DOF coupling that survives Phase 2's
    axis-only refinement. Empirically (offline LOSO on the OpenCap LabValidation cohort):
    13 of 22 active DOFs improve, best gains on hip rotation (−0.25°),
    shoulder_L flex (−0.41°), knee flex (−0.14°), hip flex (−0.11°).

    Joints listed in `_GEOM_LOCKED_OFFSETS` get the offset clamped to the
    geometric truth (ISB clinical angle of the SOMA bind-pose skeleton)
    and only the weights are fit. Removes a wasted OLS DOF where SOMA
    bind matches LaiUhlrich2022 OpenSim's neutral pose.

    Bilateral joints (knee / hip / ankle / shoulder / elbow): L+R trials
    pooled, one (weights, offset) tuple applied to both sides — claim 11
    bilateral symmetry extends to both fields.

    Returns three dicts keyed by (base, dof_name):
        scale_by_base_dof:    legacy scalar form (= |weights @ unit_idx|)
                              kept for the calibration-table audit trail
                              and human-readable Appendix A.
        offset_by_base_dof:   per-DOF offset (locked or fit).
        weights_by_base_dof:  3-tuple (w0, w1, w2) — the primary calibration.
    """
    print("[calibrate] Phase 3: per-DOF joint matrix-form fit "
          "(weights·c3vec + offset, bilateral L+R pooled) ...")
    scale_by_base_dof: dict[tuple[str, str], float] = {}
    offset_by_base_dof: dict[tuple[str, str], float] = {}
    weights_by_base_dof: dict[tuple[str, str], tuple[float, float, float]] = {}
    for base, (order, perm, picks_dict) in refined_picks.items():
        sides = sorted({s for (s, _) in picks_dict})
        any_side = sides[0]
        axes_list = axes_per_side.get(any_side)
        if axes_list is None:
            continue
        e1, e2, e3 = (np.asarray(a, dtype=float) for a in axes_list)
        # Collect (c3vec, gt) pairs per dof_name, across bilateral sides.
        # c3vec is the full Cardan triple — no sign or component-index
        # selection at this point; the weights vector subsumes both.
        pooled: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
        for side in sides:
            for frames, mats, gt_dofs, lag in joint_cache.get(side, []):
                finite = ~np.isnan(mats).any(axis=(1, 2))
                dets = np.full(len(mats), np.nan)
                if finite.any():
                    dets[finite] = np.linalg.det(mats[finite])
                valid = finite & np.isfinite(dets) & (dets > 0.5)
                if not valid.any():
                    continue
                R_clean = mats[valid]
                q_rad = decompose_custom_axes(R_clean, e1, e2, e3)
                q_deg = np.full((len(mats), 3), np.nan)
                q_deg[valid] = np.degrees(q_rad)
                for dof_name, gt_pair in gt_dofs.items():
                    pick = picks_dict.get((side, dof_name))
                    if pick is None:
                        continue
                    # Bilateral sign: the L and R Cardan outputs may need
                    # opposite signs to align with shared GT. Phase 1
                    # picks per-side signs; apply them to c3vec by
                    # multiplying the three components by the side's
                    # sign on the active index (mirror convention).
                    # Operationally simpler: just flip the active index's
                    # raw_signed = sign · c[idx], then assemble c3vec with
                    # OTHER components carrying the same side-pick sign.
                    side_sign = pick["sign"]
                    c3vec = side_sign * q_deg  # (n, 3)
                    f_gt, v_gt = gt_pair
                    common = np.intersect1d(frames, f_gt)
                    if len(common) < 5:
                        continue
                    ip = np.searchsorted(frames, common)
                    ig = np.searchsorted(f_gt, common)
                    pred_3vec = c3vec[ip]
                    gt = v_gt[ig]
                    # Apply per-trial lag to GT (matches v9 behaviour).
                    pa, ga = apply_lag(pred_3vec[:, 0], gt, lag)
                    mask = ~np.isnan(pred_3vec).any(axis=1) & ~np.isnan(ga)
                    if mask.sum() < 5:
                        continue
                    pooled[dof_name].append((pred_3vec[mask], ga[mask]))
        # Matrix-form OLS per dof_name.
        for dof_name, pairs in pooled.items():
            xs = np.concatenate([p for p, _ in pairs], axis=0)   # (N, 3)
            ys = np.concatenate([g for _, g in pairs])           # (N,)
            n_pts = xs.shape[0]
            if n_pts < 20:
                weights = (0.0, 0.0, 1.0)
                offset = documented_offset(base, dof_name)
                scale_by_base_dof[(base, dof_name)] = 1.0
                offset_by_base_dof[(base, dof_name)] = offset
                weights_by_base_dof[(base, dof_name)] = weights
                continue
            # Geometric-truth offset lock (knee, elbow, ankle_L).
            locked_off = _GEOM_LOCKED_OFFSETS.get((base + "_R", dof_name))
            if locked_off is None:
                locked_off = _GEOM_LOCKED_OFFSETS.get((base + "_L", dof_name))
            if locked_off is None:
                locked_off = _GEOM_LOCKED_OFFSETS.get((base, dof_name))
            if locked_off is not None:
                # Fit only weights with offset clamped: gt - off = w · c3vec.
                ys_shift = ys - locked_off
                w_hat, *_ = np.linalg.lstsq(xs, ys_shift, rcond=None)
                weights = (float(w_hat[0]), float(w_hat[1]), float(w_hat[2]))
                offset = float(locked_off)
                lock_tag = " (geom-locked)"
            else:
                # Free OLS with intercept.
                X = np.column_stack([xs, np.ones(n_pts)])         # (N, 4)
                beta_hat, *_ = np.linalg.lstsq(X, ys, rcond=None)
                weights = (float(beta_hat[0]), float(beta_hat[1]), float(beta_hat[2]))
                offset = float(beta_hat[3])
                lock_tag = ""
            # Sanity bound on weights norm.
            w_norm = float(np.linalg.norm(weights))
            if not (0.1 < w_norm < 10.0):
                doc_off = documented_offset(base, dof_name)
                print(f"[calibrate]   {base}/{dof_name} weights norm "
                      f"{w_norm:.3f} out of sane range, falling back to "
                      f"identity (idx-only weight, doc_offset)")
                fields = next((picks_dict[(s, dof_name)] for s in sides
                                if (s, dof_name) in picks_dict), None)
                if fields is not None:
                    weights = tuple(1.0 if i == fields["idx"] else 0.0
                                     for i in range(3))
                else:
                    weights = (0.0, 0.0, 1.0)
                offset = doc_off
            doc_off = documented_offset(base, dof_name)
            # Derive a legacy scalar `scale` from the dominant weight
            # component for human-readable Appendix A tables.
            dom_idx = int(np.argmax(np.abs(weights)))
            scale_legacy = float(abs(weights[dom_idx]))
            scale_by_base_dof[(base, dof_name)] = scale_legacy
            offset_by_base_dof[(base, dof_name)] = offset
            weights_by_base_dof[(base, dof_name)] = weights
            print(f"[calibrate]   {base:<11} {dof_name:<10} "
                  f"weights=({weights[0]:+.3f},{weights[1]:+.3f},{weights[2]:+.3f})  "
                  f"offset={offset:+7.3f}°  "
                  f"(doc_offset={doc_off:+7.3f}°)  "
                  f"n_frames={n_pts}{lock_tag}")
    return scale_by_base_dof, offset_by_base_dof, weights_by_base_dof

