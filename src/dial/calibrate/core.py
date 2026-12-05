"""Public `calibrate(bundle, ...)` entry point + LOSO held-out evaluation.

Ties the three phases of paper §2.3 into a single function call:

  Phase 1 — axis ordering and sign     (`phase1._pick_table`)
  Phase 2 — axis refinement             (`phase2._phase2_refine`)
  Phase 3 — weights and offset          (`phase3._phase3_linear_fit`)

When `held_out_subject` is set, the held-out subject's trials are
excluded from the fit; after the fit, those trials are scored against
the fitted mapping (the LOSO per-fold primitive of paper §2.4). The
LOSO orchestrator in `dial.loso` calls this function once per
fold.

Output: a JSON-ready calibration payload conforming to the schema in
`dial.mapping`.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
from scipy import stats
from scipy.spatial.transform import Rotation

from dial.validation.bundle import Bundle, joint_base
from dial.calibrate.lag import apply_lag, trial_lag_knee
from dial.calibrate.phase1 import _pick_table, _score_trial
from dial.calibrate.phase2 import _phase2_refine
from dial.calibrate.phase3 import _phase3_linear_fit
# swing-twist replaces Cardan as the one decomposition for every searched joint; the table path reads each joint in
# its lab chain's own order (dial.calibrate.fixed).
from dial.kinematics.decompose import decompose_custom_axes as decompose_cardan
from dial.kinematics.decompose import decompose_swing_twist
from dial.signals.filter import lowpass


class CalibrationError(RuntimeError):
    """Raised when calibration cannot proceed (e.g. no data)."""


# Joints fit by the calibration. Knee/elbow are 1-DOF anatomically;
# ankle is 2-DOF; the rest are 3-DOF. Single source of truth lives in
# phase1.py so both modules see the same set.
from dial.calibrate.phase1 import _CALIBRATION_JOINTS  # noqa: E402


def calibrate(bundle: Bundle, cohort: str | None = None,
              held_out_subject: int | None = None,
              precomputed_axes: dict | None = None,
              precomputed_picks: dict | None = None,
              fixed: tuple[dict, dict, dict] | None = None,
              fit_tilt: bool = False) -> dict:
    """Run the three-phase calibration on a validation bundle.

    PRED and GT are both anchored to absolute mocap time via
    `frame_idx`, so trials line up by frame intersection alone — no
    sync search inside the joint loop (a per-trial pooled lag is fit
    once across all sync DOFs). Returns the calibration JSON payload.

    Phase 1: discrete pick over (order × idx-permutation × bilateral
    signs). Phase 2: continuous-axis Cardan refinement via L-BFGS-B on
    tangent-plane perturbations of the Phase 1 axes (6 free params per
    joint, capped at ~23° tilt). Phase 3: per-DOF linear projection
    weights fit WITH a free intercept; the offset δ is that intercept,
    the rest-pose zero-point, uniform for every joint.

    If `held_out_subject` is set, that subject's trials are excluded
    from both Phase 1 and Phase 2 fitting; after the fit, the held-out
    subject's per-DOF Pearson r / bias under the fitted axes are
    attached to the payload under `held_out`. This is the per-fold
    primitive for leave-one-subject-out validation.

    `fixed` = (axes_per_side, picks_per_base, offset_by_base_dof) from
    `dial.calibrate.fixed.fixed_calibration`: Phases 1 and 2 and the offsets
    are read from the SOMA -> lab model table instead of searched for, and
    Phase 3 fits only the weights. With `fit_tilt` each side's table axes
    may also lean (Phase 2 on the table's start, `tilt_table_axes`), to take
    up the body model's own systematic lean.
    """
    print("[calibrate] pre-fetching GT angles...")
    gt_index = bundle.load_gt_per_trial(cohort=cohort)
    if not gt_index:
        raise CalibrationError(f"no GT trials in bundle (cohort={cohort!r})")
    print(f"[calibrate] GT angles prepared for {len(gt_index)} trials")
    if held_out_subject is not None:
        print(f"[calibrate] LOSO fold: holding out subject {held_out_subject}")

    Stat = dict[tuple[str, str, str, int, int], list[tuple[float, float]]]
    trial_stats: Stat = defaultdict(list)
    seen_runs: set[str] = set()
    cur_run_key: str | None = None
    cur_sub_seq: tuple | None = None
    cur_joints: dict = {}
    # Phase 2 cache: per-joint list of (frames, mats, gt_dofs, lag) trials.
    # Fit cache (8-subject) feeds Phase 1 + Phase 2; held cache (1-subject)
    # is scored AFTER fit with the fitted axes for LOSO held-out metrics.
    joint_cache: dict[str, list[tuple]] = defaultdict(list)
    joint_cache_held: dict[str, list[tuple]] = defaultdict(list)
    n_held_trials = 0

    def _score(joints, sub_seq):
        nonlocal n_held_trials
        gt = gt_index.get(sub_seq, {})
        is_held = held_out_subject is not None and sub_seq[0] == held_out_subject
        # Phase 1 fit only consumes non-held trials.
        if not is_held:
            _score_trial(joints, gt, trial_stats)
        if joints:
            lag = trial_lag_knee(joints, gt)
            target = joint_cache_held if is_held else joint_cache
            for joint, (frames, mats) in joints.items():
                if joint not in _CALIBRATION_JOINTS:
                    continue
                gt_dofs = {dof: pair for (j, dof), pair in gt.items()
                           if j == joint}
                if gt_dofs:
                    target[joint].append((frames, mats, gt_dofs, lag))
            if is_held:
                n_held_trials += 1

    for trial_key, sub, seq, joint, mats_pair in bundle.iter_pred_matrices(cohort=cohort):
        sub_seq = (sub, seq)
        if cur_run_key is not None and trial_key != cur_run_key:
            _score(cur_joints, cur_sub_seq)
            cur_joints = {}
            seen_runs.add(cur_run_key)
        cur_run_key = trial_key
        cur_sub_seq = sub_seq
        cur_joints[joint] = mats_pair
    if cur_joints:
        _score(cur_joints, cur_sub_seq)
        seen_runs.add(cur_run_key)

    picks_per_base, total_r = _pick_table(trial_stats)
    for base, (order, perm, picks_dict) in sorted(picks_per_base.items()):
        print(f"[calibrate] {base:<10} order={order} perm={perm}")
        for (side, dof_name), fields in sorted(picks_dict.items()):
            print(f"[calibrate]   {side:<11} {dof_name:<10} "
                  f"idx={fields['idx']} sign={fields['sign']:+d} "
                  f"r_mean={fields['mean_r']:+.3f}")
    print(f"[calibrate] Phase 1: picked {len(picks_per_base)} joints, "
          f"total_r={total_r:.3f}")

    fixed_offsets = None
    decompose, decomposition = decompose_swing_twist, "swing_twist"
    if fixed is not None:
        decompose, decomposition = decompose_cardan, "cardan"
        axes_per_side, refined_picks, fixed_offsets = fixed
        total_r_phase2 = total_r
        print("[calibrate] Phases 1-2 and offsets FIXED: read from the SOMA -> lab model table")
        if fit_tilt:
            from dial.calibrate.phase2 import tilt_table_axes
            print("[calibrate] Phase 2 on the table's axes: fitting each side's lean ...")
            axes_per_side = tilt_table_axes(axes_per_side, refined_picks, joint_cache, decompose)
    elif precomputed_axes is not None:
        # Fast Phase-3-only re-run ( follow-up): reuse saved Phase-2
        # axes + picks and skip the heavy L-BFGS axis refinement. Phase 1 still
        # ran above (cheap) to build joint_cache + lags; its picks are replaced.
        print("[calibrate] Phase 2 SKIPPED: using precomputed axes + picks")
        axes_per_side = precomputed_axes
        refined_picks = precomputed_picks
        total_r_phase2 = total_r
    else:
        print("[calibrate] Phase 2: continuous-axis refinement ...")
        axes_per_side, refined_picks, _diag, total_r_phase2 = _phase2_refine(
            picks_per_base, joint_cache)
        delta = total_r_phase2 - total_r
        print(f"[calibrate] Phase 2: total_r={total_r_phase2:.3f} "
              f"(Δ={delta:+.3f} vs Phase 1)")

    scale_by_base_dof, offset_by_base_dof, weights_by_base_dof = _phase3_linear_fit(
        refined_picks, axes_per_side, joint_cache, fixed_offsets, decompose=decompose)

    held_out_block = None
    if held_out_subject is not None:
        if n_held_trials == 0:
            print(f"[calibrate] WARNING: held-out subject "
                  f"{held_out_subject} has no trials in this batch")
        else:
            held_out_block = _evaluate_held_out(
                refined_picks, axes_per_side, joint_cache_held,
                held_out_subject, n_held_trials,
                scale_by_base_dof=scale_by_base_dof,
                offset_by_base_dof=offset_by_base_dof,
                weights_by_base_dof=weights_by_base_dof,
                decompose=decompose,
            )

    fit_source = (
        f"bundle {bundle.root.name}"
        + (f" excl. subject {held_out_subject}" if held_out_subject is not None else "")
    )
    return _picks_to_payload(
        refined_picks, fit_source, cohort, len(seen_runs), total_r_phase2,
        axes_per_side=axes_per_side,
        held_out_block=held_out_block,
        scale_by_base_dof=scale_by_base_dof,
        offset_by_base_dof=offset_by_base_dof,
        weights_by_base_dof=weights_by_base_dof,
        decomposition=decomposition,
    )


def _rounded_r(value: float | None) -> float | None:
    """A pick's Phase 1 r for the payload; None when the pick was given, not searched."""
    return None if value is None else round(value, 4)


def _evaluate_held_out(
    refined_picks: dict,
    axes_per_side: dict[str, list[list[float]]],
    joint_cache_held: dict[str, list[tuple]],
    held_out_subject: int,
    n_trials: int,
    scale_by_base_dof: dict[tuple[str, str], float] | None = None,
    offset_by_base_dof: dict[tuple[str, str], float] | None = None,
    weights_by_base_dof: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    decompose=decompose_swing_twist,
) -> dict:
    """Score the held-out subject's trials with the fitted axes + Phase 1
    picks + Phase 3 weights / offsets.

    Production chain (matrix form): PRED = weights · raw_3vec + offset.
    Legacy chain (when weights absent): PRED = scale · sign · raw[idx] + offset.
    """
    print(f"[calibrate] LOSO held-out evaluation: subject "
          f"{held_out_subject} ({n_trials} trials)")
    by_joint: dict[str, dict] = {}
    total_r_held = 0.0
    for base, (order, perm, picks_dict) in refined_picks.items():
        sides = sorted({s for (s, _) in picks_dict})
        any_side = sides[0]
        axes_list = axes_per_side.get(any_side)
        if axes_list is None:
            continue
        e1, e2, e3 = (np.asarray(a, dtype=float) for a in axes_list)
        cache_by_side_held = {side: joint_cache_held.get(side, [])
                              for side in sides}
        if not any(cache_by_side_held.values()):
            continue
        # Build per-DOF offset + scale lookups for this joint.
        # δ is the free-fit intercept from Phase 3;
        # a missing key means no fit for that DOF → no zero-point shift (0.0).
        offsets_by_dof = {}
        for (_side, dof_name) in picks_dict:
            if offset_by_base_dof and (base, dof_name) in offset_by_base_dof:
                offsets_by_dof[dof_name] = offset_by_base_dof[(base, dof_name)]
            else:
                offsets_by_dof[dof_name] = 0.0
        scales_by_dof = {}
        if scale_by_base_dof:
            for (_side, dof_name) in picks_dict:
                scales_by_dof[dof_name] = scale_by_base_dof.get(
                    (base, dof_name), 1.0)
        weights_by_dof = {}
        if weights_by_base_dof:
            for (_side, dof_name) in picks_dict:
                w = weights_by_base_dof.get((base, dof_name))
                if w is not None:
                    weights_by_dof[dof_name] = w
        per_dof = _held_out_production_metrics(
            e1, e2, e3, picks_dict, cache_by_side_held,
            offsets_by_dof, scales_by_dof=scales_by_dof,
            weights_by_dof=weights_by_dof,
            axes_by_side={side: axes_per_side[side] for side in sides if side in axes_per_side},
            decompose=decompose,
        )
        joint_block: dict = {}
        for (side, dof_name), cell in per_dof.items():
            key = f"{side}/{dof_name}"
            joint_block[key] = {
                "r":    round(cell["r"], 4) if cell["r"] is not None else None,
                "bias": round(cell["bias"], 3),
                "rmse": round(cell["rmse"], 3),
            }
            if cell["r"] is not None:
                total_r_held += cell["r"]
        by_joint[base] = joint_block
        r_sum = sum(c["r"] for c in per_dof.values() if c["r"] is not None)
        print(f"[calibrate]   {base:<11} held-out r_total={r_sum:.3f}")
    print(f"[calibrate] LOSO held-out total_r={total_r_held:.3f}")
    return {
        "held_out_subject": held_out_subject,
        "n_trials": n_trials,
        "total_r": round(total_r_held, 3),
        "by_joint": by_joint,
    }


def _held_out_production_metrics(
    e1: np.ndarray, e2: np.ndarray, e3: np.ndarray,
    base_picks: dict,
    cache_by_side: dict[str, list[tuple]],
    offsets_by_dof: dict[str, float],
    scales_by_dof: dict[str, float] | None = None,
    weights_by_dof: dict[str, tuple[float, float, float]] | None = None,
    axes_by_side: dict[str, list[list[float]]] | None = None,
    decompose=decompose_swing_twist,
) -> dict[tuple[str, str], dict]:
    """Production-side r, RMSE, bias per (side, DOF) on the held-out cache.

    Applies either:
      * matrix form (when weights present): `PRED = weights · raw_3vec + offset`
      * legacy scalar form: `PRED = scale · sign · raw[idx] + offset`

    Same chain as `extract_clinical_angles` so held-out metrics match
    what production will report after the calibration table ships.
    """
    scales_by_dof = scales_by_dof or {}
    weights_by_dof = weights_by_dof or {}
    from collections import defaultdict as _dd
    per_trial_r: dict[tuple[str, str], list[float]] = _dd(list)
    per_trial_residuals: dict[tuple[str, str], list[tuple[float, float, int]]] = _dd(list)
    # (sum_residual, sum_sq_residual, n_samples) per trial

    for side, trials in cache_by_side.items():
        if axes_by_side and side in axes_by_side:
            e1, e2, e3 = (np.asarray(a, dtype=float) for a in axes_by_side[side])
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
            # Lock flag from middle-axis (index 1) — matches production.
            beta_rad = np.radians(q_deg[..., 1])
            lock = np.abs(np.cos(beta_rad)) < 0.05  # production threshold default
            for dof_name, gt_pair in gt_dofs.items():
                pick = base_picks.get((side, dof_name))
                if pick is None:
                    continue
                idx, sign = pick["idx"], pick["sign"]
                offset = offsets_by_dof.get(dof_name, 0.0)
                scale = scales_by_dof.get(dof_name, 1.0)
                weights = weights_by_dof.get(dof_name)
                # PRODUCTION pred: matrix form (weights · q_3vec + offset)
                # when weights present, else legacy scalar form.
                # Followed by the same 6 Hz Butterworth low-pass.
                if weights is not None:
                    w = np.asarray(weights, dtype=float)
                    # Side-symmetric: apply per-side sign to q_3vec so the
                    # bilateral L+R fit applies the same weights to both.
                    pred_full = (sign * q_deg) @ w + offset
                else:
                    pred_full = scale * sign * q_deg[..., idx] + offset
                # Mask locked frames before the lowpass (matches production's
                # lock-aware filter; stops locked-frame noise from smearing
                # into ~10-frame neighbourhoods through the Butterworth).
                pred_full = np.where(lock, np.nan, pred_full)
                pred_full = lowpass(pred_full, 100.0)  # GT grid is 100 Hz
                f_gt, v_gt = gt_pair
                # FILTER GT WITH THE SAME 6 Hz BUTTERWORTH AS PRED.
                # Without this, the comparison has a phase + magnitude
                # mismatch at high-velocity moments (drop-jump landings,
                # fast swing) where pred is attenuated and GT isn't. The
                # residual-vs-GT-velocity correlation diagnostic on subject 8
                # showed |r|>0.9 on several trial-cameras — classic
                # filter-mismatch signature.
                v_gt_filtered = lowpass(v_gt.astype(float), 100.0)
                common = np.intersect1d(frames, f_gt)
                if len(common) < 5:
                    continue
                ip = np.searchsorted(frames, common)
                ig = np.searchsorted(f_gt, common)
                pred = pred_full[ip]; gt = v_gt_filtered[ig]
                pa, ga = apply_lag(pred, gt, lag)
                mask = ~np.isnan(pa) & ~np.isnan(ga)
                if mask.sum() < 5:
                    continue
                p, g = pa[mask], ga[mask]
                # r (shift-invariant; offset doesn't affect it)
                if p.std() > 0 and g.std() > 0:
                    try:
                        r_val, _ = stats.pearsonr(p, g)
                        per_trial_r[(side, dof_name)].append(float(r_val))
                    except Exception:
                        pass
                # residual: PRED - GT (production)
                residual = p - g
                per_trial_residuals[(side, dof_name)].append(
                    (float(np.sum(residual)),
                     float(np.sum(residual ** 2)),
                     int(mask.sum()))
                )
    out: dict[tuple[str, str], dict] = {}
    keys = set(per_trial_r) | set(per_trial_residuals)
    for key in keys:
        rs = per_trial_r.get(key, [])
        res = per_trial_residuals.get(key, [])
        total_sum = sum(s for s, _, _ in res)
        total_ssq = sum(ssq for _, ssq, _ in res)
        total_n = sum(n for _, _, n in res)
        bias = total_sum / total_n if total_n else float("nan")
        rmse = (total_ssq / total_n) ** 0.5 if total_n else float("nan")
        out[key] = {
            "r":    float(np.mean(rs)) if rs else None,
            "bias": bias,
            "rmse": rmse,
        }
    return out


def _picks_to_payload(
    picks_per_base: dict,
    fit_source: str,
    cohort: str | None,
    n_trials: int,
    total_r: float,
    axes_per_side: dict[str, list[list[float]]] | None = None,
    held_out_block: dict | None = None,
    scale_by_base_dof: dict[tuple[str, str], float] | None = None,
    offset_by_base_dof: dict[tuple[str, str], float] | None = None,
    weights_by_base_dof: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    decomposition: str = "swing_twist",
) -> dict:
    """Build the JSON payload from search picks.

    Each joint emits exactly 3 DOF entries (one per Cardan output index)
    with first-class `(component_index, sign, offset)`. DOFs without a
    pick (no GT — e.g. knee rotation/adduction, ankle rotation) get
    `informational: true` with sign=+1, offset=0, and a synthetic name
    `_off_axis_<idx>`. Pelvis transverse rotation keeps
    `source: "com_yaw"` (sourced from COM-yaw at extraction time).

    Zero-point offsets are the free-fit intercept δ from Phase 3:
    the constant that best aligns PRED to the reference angles under the
    fitted axes + weights. δ is keyed per (joint base, DOF) and bilaterally
    shared (one δ applied to both sides), so symmetry holds by construction.
    """
    joints_block: dict[str, dict] = {}
    for base, (order, perm, picks_dict) in picks_per_base.items():
        sides = sorted({s for (s, _) in picks_dict})
        for side in sides:
            # Build all 3 DOF entries indexed by component_index.
            dofs: list[dict] = []
            for idx, dof_name in enumerate(perm):
                fields = picks_dict.get((side, dof_name))
                # Pelvis special: rotation slot routes to COM-yaw.
                pelvis_rot = (base == "pelvis" and dof_name == "rotation")
                if fields is not None and not pelvis_rot:
                    offset = (offset_by_base_dof or {}).get((base, dof_name), 0.0)
                    scale = (scale_by_base_dof or {}).get((base, dof_name), 1.0)
                    weights = (weights_by_base_dof or {}).get((base, dof_name))
                    dof_entry = {
                        "name": dof_name,
                        "component_index": idx,
                        "sign": fields["sign"],
                        "offset": offset,
                        "informational": False,
                        "fit_r": _rounded_r(fields["mean_r"]),
                    }
                    if scale != 1.0:
                        dof_entry["scale"] = round(scale, 6)
                    if weights is not None:
                        dof_entry["weights"] = [round(float(w), 6) for w in weights]
                    dofs.append(dof_entry)
                elif pelvis_rot:
                    # Always informational + COM-yaw source for pelvis rot.
                    scale = (scale_by_base_dof or {}).get((base, "rotation"), 1.0)
                    refit_off = (offset_by_base_dof or {}).get((base, "rotation"))
                    entry = {
                        "name": "rotation",
                        "component_index": idx,
                        "sign": (fields["sign"] if fields else 1),
                        "offset": refit_off if refit_off is not None else 0.0,
                        "informational": True,
                        "source": "com_yaw",
                    }
                    if fields:
                        entry["fit_r"] = _rounded_r(fields["mean_r"])
                    if scale != 1.0:
                        entry["scale"] = round(scale, 6)
                    dofs.append(entry)
                else:
                    # No GT for this DOF on this joint — informational with
                    # default zero offset + positive sign. Keeps the DOF
                    # in the Cardan reconstruction path.
                    dofs.append({
                        "name": f"_off_axis_{idx}",
                        "component_index": idx,
                        "sign": 1,
                        "offset": 0.0,
                        "informational": True,
                    })
            entry: dict = {
                "order": order,
                "decomposition": decomposition,
                "lock_threshold": 0.05,
            }
            if axes_per_side is not None and side in axes_per_side:
                entry["axes"] = axes_per_side[side]
            entry["dofs"] = dofs
            joints_block[side] = entry

    payload: dict = {
        "method": "dial-v1",
        "fit_source": (
            f"{fit_source}, cohort {cohort or 'all'} = {n_trials} trials, "
            f"per-joint Cardan order × component-index permutation × bilateral signs."
        ),
        "fit_date": time.strftime("%Y-%m-%d", time.gmtime()),
        "_total_r": round(total_r, 3),
        "joints": joints_block,
    }
    if held_out_block is not None:
        payload["held_out"] = held_out_block
    return payload
