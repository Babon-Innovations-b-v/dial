"""Phase 3 (paper §2.3): weights and rest-pose offset per (joint, DOF).

Produces the two corrections of Step 3 of the extraction (paper §2.2):
the three amplitude weights (w₁, w₂, w₃) and the rest-pose offset δ.
Per (joint base, clinical DOF), the production decode is

    PRED = sign · (w₁·c₀ + w₂·c₁ + w₃·c₂) + δ

δ is the free-fit OLS intercept, uniform for EVERY joint. It is the
constant that best aligns PRED to the reference (OpenSim) angles across the
fit data, so it absorbs the model→OpenSim convention offset at each joint's
clinical zero.

A geometric zero-point (δ = −sign·(weights·q_raw_neutral), read from a baked
neutral motion) was used for the arms under. It is only valid when the
decode is LINEAR in the raw angles: Cardan was, swing-twist is not
(arccos swing angle), so it mis-zeroed the arms by up to 122° (MHR elbow).
Held-out proof (both models) showed the free intercept lands the arms within
single-digit degrees of GT and transfers across subjects. The geometric path,
its neutral-motion input, and the per-joint `body_model` selector are removed:
one uniform offset rule to match the one uniform decomposition (patent
P62056409NL1).

Bilateral joints share a single set of weights and one δ; the per-side sign
from Phase 1 is multiplied into the three magnitudes (c₀, c₁, c₂) before the
OLS, so the L+R data pools into a single fit.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from dial.calibrate.lag import apply_lag
# swing-twist replaces Cardan as the one decomposition for every searched joint; the table path passes its own.
from dial.kinematics.decompose import decompose_swing_twist

# Ridge strength for the per-DOF weight fit. Bounds the ill-conditioned
# hinge weights (collinear 1-DOF channels) so deep bends extrapolate instead of
# blowing up; no held-out accuracy cost. Tuned on the pooled per-DOF frame count.
_RIDGE_LAMBDA = 1e5
# How near its middle turn's +-90 deg a Cardan-read frame may come and still teach the weights (deg).
_NEAR_LOCK_DEG = 70.0


def _phase3_linear_fit(
    refined_picks: dict,
    axes_per_side: dict[str, list[list[float]]],
    joint_cache: dict[str, list[tuple]],
    fixed_offsets: dict[tuple[str, str], float] | None = None,
    decompose=decompose_swing_twist,
) -> tuple[
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
    dict[tuple[str, str], tuple[float, float, float]],
]:
    """Per (joint base, DOF), fit a 3-weight linear map with a free intercept.

    Matrix-form OLS WITH a free intercept:

        gt_dof  =  w0 · c0 + w1 · c1 + w2 · c2 + δ

    fit on `c3vec = sign · q_raw`. The weights carry the amplitude and
    cross-DOF coupling that survives Phase 2's axis-only refinement; the
    intercept δ is the rest-pose zero-point (uniform for every joint,).

    Bilateral joints (knee / hip / ankle / shoulder / elbow): L+R trials
    pooled, one (weights, δ) tuple applied to both sides — claim 11
    bilateral symmetry extends to both fields.

    Returns three dicts keyed by (base, dof_name):
        scale_by_base_dof:    legacy scalar form (= |weights @ dom_idx|)
                              kept for the calibration-table audit trail
                              and human-readable Appendix A.
        offset_by_base_dof:   the free-fit intercept δ, or the given one.

    `fixed_offsets` ({(base, dof): δ}, `dial.calibrate.fixed`): δ is not fitted
    but given, and only the weights are fit, to `gt - δ` with no intercept.
    Each side is decoded on its own side's axes.
        weights_by_base_dof:  3-tuple (w0, w1, w2) — the primary calibration.
    """
    print("[calibrate] Phase 3: per-DOF joint matrix-form fit "
          "(free-intercept weights·c3vec, bilateral L+R pooled) ...")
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
        # c3vec is the full decode triple with the per-side sign folded in.
        pooled: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
        for side in sides:
            e1, e2, e3 = (np.asarray(a, dtype=float) for a in axes_per_side.get(side, axes_list))
            for frames, mats, gt_dofs, lag in joint_cache.get(side, []):
                finite = ~np.isnan(mats).any(axis=(1, 2))
                dets = np.full(len(mats), np.nan)
                if finite.any():
                    dets[finite] = np.linalg.det(mats[finite])
                valid = finite & np.isfinite(dets) & (dets > 0.5)
                if not valid.any():
                    continue
                R_clean = mats[valid]
                q_rad = decompose(R_clean, e1, e2, e3)
                q_deg = np.full((len(mats), 3), np.nan)
                q_deg[valid] = np.degrees(q_rad)
                if decompose is not decompose_swing_twist:
                    # A Cardan read near its middle turn's +-90 deg (an arm straight out to the side, read as flexion
                    # then adduction) splits one pose between the outer two turns any way it likes: such frames
                    # teach the weights noise, so they are left out of the fit.
                    q_deg[np.abs(q_deg[:, 1]) > _NEAR_LOCK_DEG] = np.nan
                for dof_name, gt_pair in gt_dofs.items():
                    pick = picks_dict.get((side, dof_name))
                    if pick is None:
                        continue
                    side_sign = pick["sign"]
                    c3vec = side_sign * q_deg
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
        # Free-intercept matrix-form OLS per dof_name.
        for dof_name, pairs in pooled.items():
            xs = np.concatenate([p for p, _ in pairs], axis=0)   # (N, 3)
            ys = np.concatenate([g for _, g in pairs])           # (N,)
            n_pts = xs.shape[0]
            if n_pts < 20:
                weights = (0.0, 0.0, 1.0)
                scale_by_base_dof[(base, dof_name)] = 1.0
                offset_by_base_dof[(base, dof_name)] = 0.0
                weights_by_base_dof[(base, dof_name)] = weights
                continue
            # Fit weights + a free constant δ; δ is the rest-pose zero-point.
            # RIDGE-regularise the three weights (not the intercept): a 1-DOF
            # hinge has ~collinear swing-twist channels, so a plain OLS picks
            # 7-10x cancelling weights that fit in-range but amplify tiny
            # extrapolation into a 300° blow-up past the calibration range.
            # The penalty pins ‖weights‖ to ~1-2 with no accuracy cost (the big
            # weights bought <0.05° held-out), so deep bends plateau instead of
            # exploding. λ=1e5 tuned on the pooled per-DOF frame counts..
            if fixed_offsets is not None and (base, dof_name) in fixed_offsets:
                offset = float(fixed_offsets[(base, dof_name)])
                # The table already names the answer (1 on its own component): shrink toward it, not toward 0.
                fields = next((picks_dict[(s, dof_name)] for s in sides if (s, dof_name) in picks_dict), None)
                prior = np.eye(3)[fields["idx"]] if fields is not None else np.zeros(3)
                beta = np.linalg.solve(xs.T @ xs + _RIDGE_LAMBDA * np.eye(3),
                                       xs.T @ (ys - offset) + _RIDGE_LAMBDA * prior)
            else:
                X = np.column_stack([xs, np.ones(n_pts)])           # (N, 4)
                reg = np.diag([_RIDGE_LAMBDA, _RIDGE_LAMBDA, _RIDGE_LAMBDA, 0.0])
                beta = np.linalg.solve(X.T @ X + reg, X.T @ ys)
                offset = float(beta[3])
            weights = (float(beta[0]), float(beta[1]), float(beta[2]))
            # Sanity bound on weights norm.
            w_norm = float(np.linalg.norm(weights))
            if not (0.1 < w_norm < 10.0):
                print(f"[calibrate]   {base}/{dof_name} weights norm "
                      f"{w_norm:.3f} out of sane range, falling back to "
                      f"identity (idx-only weight)")
                fields = next((picks_dict[(s, dof_name)] for s in sides
                                if (s, dof_name) in picks_dict), None)
                if fields is not None:
                    weights = tuple(1.0 if i == fields["idx"] else 0.0
                                     for i in range(3))
                else:
                    weights = (0.0, 0.0, 1.0)
            # Derive a legacy scalar `scale` from the dominant weight
            # component for human-readable Appendix A tables.
            dom_idx = int(np.argmax(np.abs(weights)))
            scale_legacy = float(abs(weights[dom_idx]))
            scale_by_base_dof[(base, dof_name)] = scale_legacy
            offset_by_base_dof[(base, dof_name)] = offset
            weights_by_base_dof[(base, dof_name)] = weights
            print(f"[calibrate]   {base:<11} {dof_name:<10} "
                  f"weights=({weights[0]:+.3f},{weights[1]:+.3f},{weights[2]:+.3f})  "
                  f"δ={offset:+7.3f}°  "
                  f"n_frames={n_pts}")
    return scale_by_base_dof, offset_by_base_dof, weights_by_base_dof
