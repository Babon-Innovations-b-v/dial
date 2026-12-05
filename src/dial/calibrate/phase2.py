"""Phase 2 (paper §2.3): refine the three rotation axes per joint.

The body-frame axes from Phase 1 are perturbed continuously via
L-BFGS-B on 6 tangent-plane parameters per joint base (3 axes × 2
tangent-plane directions). Each axis can tilt up to ~57° from its
starting orientation, bounded so the axis triplet stays a non-
degenerate basis.

Bilateral joints (hip, knee, ankle, shoulder, elbow) fit a single set
of axes over the combined L+R trials; the per-side sign from Phase 1
distinguishes the sides at decode time. The refined axes go into the
calibration table as the three unit vectors used by Step 2 of the
extraction (paper §2.2).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

import numpy as np
from scipy import optimize, stats

from dial.validation.bundle import joint_base
from dial.calibrate.lag import apply_lag
# swing-twist replaces Cardan as the one decomposition for every searched joint; the table path passes its own.
from dial.kinematics.decompose import decompose_swing_twist


# Tangent-plane parameter bound (rad). 1.0 rad ≈ 57° leaves headroom
# beyond observed anatomical offsets (pelvis-e2 ~45°, elbow axes
# 43–45°) without letting the axis triplet collapse to a near-degenerate
# basis.
_PHASE2_TANGENT_BOUND = 1.0
_PHASE2_MAX_ITER = 80
_PHASE2_MIN_DET = 0.1
# How far the table path lets each of its lab axes lean (rad, ~20 deg): room for the body model's own systematic lean,
# not enough to swap one plane for another.
_TILT_BOUND = 0.35


# Body-frame axes per Cardan order (used to init Phase 2 from Phase 1).
from dial.calibrate.phase1 import _CARDAN_ORDERS  # noqa: E402

# swing-twist init frame: twist axis = the order's first axis (the bone
# long axis); the two body axes perpendicular to it span the swing plane. This
# is always 3 distinct axes (no degenerate proper-Euler repeat), which the
# swing-twist decode requires, and L-BFGS-B refines it from here.
_BODY_AXES = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
_ORDER_TO_BODY_AXES: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
    o: (_BODY_AXES["xyz".index(o[0])],
        _BODY_AXES[("xyz".index(o[0]) + 1) % 3],
        _BODY_AXES[("xyz".index(o[0]) + 2) % 3])
    for o in _CARDAN_ORDERS
}


def _tangent_basis(e0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal tangent vectors at e0 on the unit sphere."""
    helper = (np.array([1.0, 0.0, 0.0]) if abs(e0[0]) < 0.9
              else np.array([0.0, 1.0, 0.0]))
    t1 = helper - np.dot(helper, e0) * e0
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(e0, t1)
    return t1, t2


def _axes_from_params(
    params: np.ndarray,
    body_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    tangents: tuple[tuple[np.ndarray, np.ndarray], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (e1, e2, e3) from 6 tangent-plane deltas + Phase 1 axes."""
    axes = []
    for i, e0 in enumerate(body_axes):
        t1, t2 = tangents[i]
        d1, d2 = float(params[2 * i]), float(params[2 * i + 1])
        e = e0 + d1 * t1 + d2 * t2
        e = e / np.linalg.norm(e)
        axes.append(e)
    return axes[0], axes[1], axes[2]


def _phase2_score(
    e1: np.ndarray, e2: np.ndarray, e3: np.ndarray,
    base_picks: dict,
    cache_by_side: dict[str, list[tuple]],
    decompose=decompose_swing_twist,
) -> tuple[float, dict]:
    """Decompose with (e1, e2, e3), accumulate Pearson r + bias + centered
    RMSE per (side, DOF).

    Returns `(total_r, per_dof)` where `per_dof[(side, dof_name)]` =
    {'mean_r', 'mean_bias', 'mean_centered_rmse'}. The centered RMSE is
    the per-trial RMSE on (p − mean(p)) versus (g − mean(g)) — i.e., it
    measures shape + amplitude mismatch but is invariant to constant
    offset. The Phase 2 axis refinement uses this as the loss so the
    fit closes the slope (amplitude) gap, not just the Pearson r
    (shape) gap (claim 1's axis-of-rotation field implicitly captures
    the amplitude mapping, but only if the fit objective is amplitude-
    sensitive).
    """
    if abs(np.linalg.det(np.column_stack([e1, e2, e3]))) < _PHASE2_MIN_DET:
        return -1e6, {}
    per_trial: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)
    for side, trials in cache_by_side.items():
        for frames, mats, gt_dofs, lag in trials:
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
            for dof_name, gt_pair in gt_dofs.items():
                pick = base_picks.get((side, dof_name))
                if pick is None:
                    continue
                idx, sign = pick["idx"], pick["sign"]
                pred_full = sign * q_deg[..., idx]
                f_gt, v_gt = gt_pair
                common = np.intersect1d(frames, f_gt)
                if len(common) < 5:
                    continue
                ip = np.searchsorted(frames, common)
                ig = np.searchsorted(f_gt, common)
                pred = pred_full[ip]; gt = v_gt[ig]
                pa, ga = apply_lag(pred, gt, lag)
                mask = ~np.isnan(pa) & ~np.isnan(ga)
                if mask.sum() < 5:
                    continue
                p, g = pa[mask], ga[mask]
                if p.std() == 0 or g.std() == 0:
                    continue
                try:
                    r_val, _ = stats.pearsonr(p, g)
                except Exception:
                    continue
                # Centered RMSE: amplitude-sensitive, offset-invariant.
                p_c = p - p.mean()
                g_c = g - g.mean()
                centered_rmse = float(np.sqrt(np.mean((p_c - g_c) ** 2)))
                per_trial[(side, dof_name)].append(
                    (float(r_val), float(np.mean(p - g)), centered_rmse))
    per_dof: dict = {}
    total = 0.0
    for key, pairs in per_trial.items():
        r_mean = float(np.nanmean([p[0] for p in pairs]))
        bias_mean = float(np.nanmean([p[1] for p in pairs]))
        rmse_mean = float(np.nanmean([p[2] for p in pairs]))
        per_dof[key] = {
            "mean_r": r_mean,
            "mean_bias": bias_mean,
            "mean_centered_rmse": rmse_mean,
        }
        total += r_mean
    return total, per_dof


def _tilt_one_side(args: tuple) -> tuple:
    """One side's table axes leaned to the least centred RMSE over its dofs (L-BFGS-B, bounded): (side, axes,
    rmse before, rmse after)."""
    side, start, picks, cache, decompose = args
    start = tuple(np.asarray(axis, float) for axis in start)
    tangents = tuple(_tangent_basis(axis) for axis in start)

    def rmse(params):
        _r, per_dof = _phase2_score(*_axes_from_params(params, start, tangents), picks, {side: cache}, decompose)
        return sum(cell["mean_centered_rmse"] for cell in per_dof.values()) if per_dof else 1e6

    before = rmse(np.zeros(6))
    starts = [np.zeros(6)] + list(np.random.default_rng(42).uniform(-_TILT_BOUND / 2, _TILT_BOUND / 2, (2, 6)))
    best = min((optimize.minimize(rmse, x0=x0, method="L-BFGS-B", bounds=[(-_TILT_BOUND, _TILT_BOUND)] * 6,
                                  options={"maxiter": _PHASE2_MAX_ITER, "ftol": 1e-5, "gtol": 1e-4})
                for x0 in starts), key=lambda result: result.fun)
    if best.fun >= before - 1e-3:
        return side, [list(axis) for axis in start], before, before
    return side, [list(axis) for axis in _axes_from_params(best.x, start, tangents)], before, float(best.fun)


def tilt_table_axes(axes_per_side: dict, picks_per_base: dict, joint_cache: dict, decompose) -> dict:
    """The table's axes per side, each leaned to fit the cache (the body model's own systematic lean); the picks
    and the offsets stay the table's."""
    jobs = []
    for _base, (_order, _perm, picks) in sorted(picks_per_base.items()):
        for side in sorted({side for side, _dof in picks}):
            if side in axes_per_side and joint_cache.get(side):
                jobs.append((side, axes_per_side[side], {key: value for key, value in picks.items()
                                                          if key[0] == side}, joint_cache[side], decompose))
    tilted = dict(axes_per_side)
    with ProcessPoolExecutor(max_workers=min(len(jobs), 8) or 1) as pool:
        for side, axes, before, after in pool.map(_tilt_one_side, jobs):
            lean = [np.degrees(np.arccos(np.clip(np.dot(new, old), -1, 1)))
                    for new, old in zip(axes, axes_per_side[side])]
            print(f"[calibrate]   tilt {side:<11} centred RMSE {before:6.2f} -> {after:6.2f}  "
                  f"lean ({lean[0]:.1f}, {lean[1]:.1f}, {lean[2]:.1f}) deg", flush=True)
            tilted[side] = axes
    return tilted


def _phase2_refine_one_base(args: tuple) -> tuple:
    """Standalone worker for one joint BASE — refines axes shared L/R.

    Bilateral joints (hip, knee, ankle, shoulder, elbow): one fit over
    combined L+R trials, one axis triplet applied to both sides (signs
    from Phase 1 still flip per side; offsets bilaterally averaged).
    Halves Phase 2 free params (12 axes × 6 → 6 axes × 6 = 36) and
    matches the anatomical symmetry assumption.

    Unilateral joints (pelvis, trunk): one fit over the single side's
    trials.

    Returns: `(base, order, perm, axes_list, picks_dict, sides, r0,
    r_final, elapsed_s, nfev)`.
    """
    base, order, perm, picks_dict, cache_by_side, sides = args
    body_axes = _ORDER_TO_BODY_AXES[order]
    tangents = tuple(_tangent_basis(e0) for e0 in body_axes)
    if not any(cache_by_side.values()):
        axes_list = [list(e) for e in body_axes]
        return (base, order, perm, axes_list, picks_dict, sides,
                None, None, 0.0, 0)

    r0, per_dof0 = _phase2_score(*body_axes, picks_dict, cache_by_side)
    rmse0 = sum(c["mean_centered_rmse"] for c in per_dof0.values())

    def loss(params: np.ndarray) -> float:
        # Optimise centered RMSE (amplitude-sensitive): the axes-of-rotation
        # field in the mapping (claim 1) needs to capture both shape and
        # amplitude. Pearson r is shift+scale invariant so an r-loss is
        # blind to the slope/gain mismatch we see between SOMA's body-frame
        # Cardan output and OpenSim's anatomical-axis IK ground truth.
        # Centered RMSE removes constant-offset effects (those are
        # handled by the documented zero-point offset, claim 4) but is
        # sensitive to slope (which is what the axis refinement closes).
        e1, e2, e3 = _axes_from_params(params, body_axes, tangents)
        _r, per_dof = _phase2_score(e1, e2, e3, picks_dict, cache_by_side)
        if not per_dof:
            return 1e6
        return sum(c["mean_centered_rmse"] for c in per_dof.values())

    # Multi-start L-BFGS-B: body-frame init plus 5 random tangent-plane
    # starts. Keep lowest-loss result. Same v8 fidelity.
    t0 = time.monotonic()
    starts = [np.zeros(6)]
    rng_local = np.random.default_rng(42)
    n_random_starts = 5
    bound = _PHASE2_TANGENT_BOUND
    for _ in range(n_random_starts):
        starts.append(rng_local.uniform(-bound * 0.5, bound * 0.5, size=6))
    best_loss = float("inf")
    best_x: np.ndarray | None = None
    total_nfev = 0
    for x0 in starts:
        result = optimize.minimize(
            loss, x0=x0, method="L-BFGS-B",
            bounds=[(-bound, bound)] * 6,
            options={"maxiter": _PHASE2_MAX_ITER, "ftol": 1e-5, "gtol": 1e-4},
        )
        total_nfev += int(result.nfev)
        if result.fun < best_loss:
            best_loss = result.fun
            best_x = result.x
    elapsed = time.monotonic() - t0
    if best_x is None:
        best_x = np.zeros(6)
    e1, e2, e3 = _axes_from_params(best_x, body_axes, tangents)
    r_final, per_dof = _phase2_score(e1, e2, e3, picks_dict, cache_by_side)
    rmse_final = sum(c["mean_centered_rmse"] for c in per_dof.values())
    # Keep body-frame axes if the RMSE objective didn't improve.
    if rmse_final >= rmse0 - 1e-3:
        axes_list = [list(e) for e in body_axes]
        return (base, order, perm, axes_list, picks_dict, sides,
                r0, r_final, elapsed, total_nfev)
    new_picks = {}
    for (s, dof_name), fields in picks_dict.items():
        new_fields = dict(fields)
        cell = per_dof.get((s, dof_name))
        if cell is not None:
            new_fields["mean_r"] = cell["mean_r"]
            new_fields["mean_bias"] = cell["mean_bias"]
        new_picks[(s, dof_name)] = new_fields
    axes_list = [list(e) for e in (e1, e2, e3)]
    return (base, order, perm, axes_list, new_picks, sides,
            r0, r_final, elapsed, total_nfev)


def _phase2_refine(
    picks_per_base: dict,
    joint_cache: dict[str, list[tuple]],
) -> tuple[dict, dict, dict, float]:
    """Refine each joint-BASE's Cardan axes via L-BFGS-B (combined L+R).

    Each joint base is one ProcessPool task. Bilateral joints fit ONE
    axis triplet against pooled L+R trials and assign the same axes to
    both sides; unilateral joints (pelvis, trunk) fit normally. Discrete
    (order, perm) pick stays per joint base (Phase 1's anatomical-axis-
    class choice carries through); only the precise unit-vector tilt
    varies per base.

    Returns
    -------
    axes_per_side : {side: [e1, e2, e3]} — unit-norm refined axes per
        side. For bilateral joints `axes_per_side[L] == axes_per_side[R]`.
    refined_picks : same shape as `picks_per_base` but with refined
        mean_r / mean_bias merged across both sides' results.
    per_base_diag : {base: {r0, r_final, tilts, elapsed, nfev}} for the
        report. Caller logs each entry.
    total_r : sum of refined mean_r across all (side, DOF) cells.
    """
    jobs: list[tuple] = []
    for base, (order, perm, picks_dict) in sorted(picks_per_base.items()):
        sides = sorted({side for (side, _) in picks_dict})
        cache_by_side = {side: joint_cache.get(side, []) for side in sides}
        jobs.append((base, order, perm, picks_dict, cache_by_side, sides))

    axes_per_side: dict[str, list[list[float]]] = {}
    refined_picks: dict[str, tuple] = {}
    per_base_diag: dict[str, dict] = {}
    total_r = 0.0
    print(f"[calibrate] Phase 2: running {len(jobs)} joint-bases in parallel "
          f"(bilateral mirroring: axes shared L+R) ...")
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {pool.submit(_phase2_refine_one_base, args): args[0]
                   for args in jobs}
        for fut in as_completed(futures):
            base = futures[fut]
            (b, order, perm, axes_list, picks_dict, sides, r0, r_final,
             elapsed, nfev) = fut.result()
            for side in sides:
                axes_per_side[side] = axes_list
            refined_picks[base] = (order, perm, picks_dict)
            for cell in picks_dict.values():
                total_r += cell["mean_r"]
            if r0 is None:
                print(f"[calibrate]   {base:<11} no cache, skipped")
                continue
            body_axes = _ORDER_TO_BODY_AXES[order]
            tilts = [np.degrees(np.arccos(float(np.clip(np.dot(e, e0), -1, 1))))
                     for e, e0 in zip(axes_list, body_axes)]
            tag = ("no gain" if axes_list == [list(e) for e in body_axes]
                   else f"Δ={r_final - r0:+.4f}")
            per_base_diag[base] = {
                "r0": r0, "r_final": r_final, "tilts": tilts,
                "elapsed": elapsed, "nfev": nfev, "sides": sides,
            }
            sides_tag = "+".join(sides) if len(sides) > 1 else sides[0]
            print(f"[calibrate]   {sides_tag:<11} r {r0:+.4f}→{r_final:+.4f} "
                  f"({tag}) tilts=({tilts[0]:.1f},{tilts[1]:.1f},"
                  f"{tilts[2]:.1f})° [{elapsed:.1f}s, nfev={nfev}]")

    return axes_per_side, refined_picks, per_base_diag, total_r
