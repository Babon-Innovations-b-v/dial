"""LOSO-honest envelope aggregator.

Produces the per-DOF held-out accuracy table reported as Table 1 in
the paper. For each held-out subject, the calibration produced by
`movalytics loso` on the other eight subjects is applied to that subject's
trials; per-trial metrics are then pooled across the cohort.

Pipeline per trial:

1. Look up each clinical DOF's predicted angle using the fold's
   calibration (axes + sign + weights + offset).
2. Low-pass filter both predicted and reference at 6 Hz.
3. Fit one pooled lag across all sync DOFs (knee + hip + ankle
   flexion). The lag captures the operator's video/mocap trigger
   jitter, which is constant within a trial but varies across trials.
4. Reject frame-level jitter spikes on the predicted signal (frames
   where the pre-smoothing signal differs from its own smoothed
   version by more than `SPIKE_THRESH_DEG`).
5. Compute per-trial MAE / cMAE / RMSE / cRMSE / r against the
   reference under the trial lag, on the kept frames.

Pool the per-trial metrics across the cohort using sample-weighted
aggregation. Output: one row per `(joint, dof)` in JSON.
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
from movalytics.kinematics.decompose import decompose_custom_axes
from movalytics.signals.filter import lowpass
from movalytics.mapping import JointMapping, Mapping, _from_json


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

    Returns None if fewer than 50 frames remain after masking.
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
        "mae":   float(np.mean(np.abs(res))),
        "cmae":  float(np.mean(np.abs(cen))),
        "rmse":  float(np.sqrt(np.mean(res ** 2))),
        "crmse": float(np.sqrt(np.mean(cen ** 2))),
        "bias":  bias,
        "r":     (float(np.corrcoef(p, gg)[0, 1])
                  if (p.std() > 0 and gg.std() > 0) else float("nan")),
        "n":     int(m.sum()),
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
             camera: str = "Cam1",
             exclude_activities: tuple[str, ...] = ("drop_jump",),
             ) -> dict:
    """Run the LOSO-honest envelope aggregator on a bundle.

    Args:
        bundle: open `Bundle` with rotations + GT.
        loso_report: parsed JSON of the LOSO orchestrator output, which
            contains a per-fold calibration mapping in `folds[<sub>]`.
        camera: which camera view to score (default `Cam1`).
        exclude_activities: activity buckets to exclude from the
            envelope (default excludes `drop_jump` to match the paper's
            envelope).

    Returns:
        Per-`(joint, dof)` pooled-metric dict with `MAE`, `cMAE`, `RMSE`,
        `cRMSE`, `r_mean`, `n_trials`, `frac_kept_mean`, `trial_lag_mean`.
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

    by_trial: dict[tuple[str, str], list[dict]] = defaultdict(list)
    total_kept = 0
    total_dropped = 0
    n_done = 0

    trials_index = bundle.trials(camera=camera)
    for sub in sorted(fold_mappings.keys()):
        mapping = fold_mappings[sub]
        subj_trials = trials_index[trials_index["subject_id"] == sub]
        ho_n = 0
        for _, row in subj_trials.iterrows():
            seq = row["sequence_id"]
            act = activity_for(seq)
            if act in exclude_activities:
                continue
            dof_data = _trial_dof_data(bundle, sub, seq, camera, mapping,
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
                m["subject"]   = sub
                m["sequence"]  = seq
                m["activity"]  = act
                m["trial_lag"] = trial_lag
                m["frac_kept"] = (n_keep / n_total) if n_total > 0 else 0.0
                by_trial[(joint, dof_name)].append(m)
            n_done += 1
            ho_n += 1
        print(f"[validate]   fold s={sub}: {ho_n} envelope trials", flush=True)

    total_frames = total_kept + total_dropped
    pct_kept = 100.0 * total_kept / total_frames if total_frames else 0.0
    print(f"[validate] done; total {n_done} trials, "
          f"frame filter: {pct_kept:.2f}% kept "
          f"({100 - pct_kept:.2f}% dropped, thresh={SPIKE_THRESH_DEG}°)",
          flush=True)

    rows: dict[str, dict] = {}
    for (joint, dof), trials_list in sorted(by_trial.items()):
        if not trials_list:
            continue
        rows[f"{joint}/{dof}"] = {
            "n_trials":       len(trials_list),
            "MAE":            round(pool_metric(trials_list, "mae"), 2),
            "cMAE":           round(pool_metric(trials_list, "cmae"), 2),
            "RMSE":           round(pool_metric(trials_list, "rmse"), 2),
            "cRMSE":          round(pool_metric(trials_list, "crmse"), 2),
            "r_mean":         round(float(np.mean(
                [t["r"] for t in trials_list if np.isfinite(t["r"])])), 3),
            "frac_kept_mean": round(float(np.mean(
                [t["frac_kept"] for t in trials_list])), 3),
            "trial_lag_mean": round(float(np.mean(
                [t["trial_lag"] for t in trials_list])), 2),
        }
    return rows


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


def _print_table(rows: dict) -> None:
    print()
    print("=" * 88)
    print("Per-DOF pooled accuracy under the matched envelope (Table 1)")
    print("=" * 88)
    print(f"{'DOF':<24} {'n':>4} {'MAE':>7} {'cMAE':>7} "
          f"{'RMSE':>7} {'cRMSE':>7} {'r':>7} {'kept':>6}")
    print("-" * 88)
    for k in OPENCAP_15:
        if k not in rows:
            continue
        d = rows[k]
        print(f"{k:<24} {d['n_trials']:>4} {d['MAE']:>6.2f}° {d['cMAE']:>6.2f}° "
              f"{d['RMSE']:>6.2f}° {d['cRMSE']:>6.2f}° {d['r_mean']:>+7.3f} "
              f"{d['frac_kept_mean']*100:>5.1f}%")
    print("-" * 88)
    for k in SHOULDERS_6 + ELBOWS_2 + ANKLE_INV_EV_2:
        if k not in rows:
            continue
        d = rows[k]
        print(f"{k:<24} {d['n_trials']:>4} {d['MAE']:>6.2f}° {d['cMAE']:>6.2f}° "
              f"{d['RMSE']:>6.2f}° {d['cRMSE']:>6.2f}° {d['r_mean']:>+7.3f} "
              f"{d['frac_kept_mean']*100:>5.1f}%")
    print()

    m15 = [rows[k]['MAE']    for k in OPENCAP_15 if k in rows]
    c15 = [rows[k]['cMAE']   for k in OPENCAP_15 if k in rows]
    r15 = [rows[k]['r_mean'] for k in OPENCAP_15 if k in rows]
    all_keys = OPENCAP_15 + SHOULDERS_6 + ELBOWS_2 + ANKLE_INV_EV_2
    m_all = [rows[k]['MAE']    for k in all_keys if k in rows]
    c_all = [rows[k]['cMAE']   for k in all_keys if k in rows]
    r_all = [rows[k]['r_mean'] for k in all_keys if k in rows]
    if len(m15) == len(OPENCAP_15):
        print(f"15-DOF mean (OpenCap-matched):  MAE={sum(m15)/len(m15):.2f}°  "
              f"cMAE={sum(c15)/len(c15):.2f}°  r={sum(r15)/len(r15):+.3f}")
    elif m15:
        print(f"{len(m15)}/{len(OPENCAP_15)} OpenCap-envelope DOFs present, "
              f"mean: MAE={sum(m15)/len(m15):.2f}°  "
              f"cMAE={sum(c15)/len(c15):.2f}°  r={sum(r15)/len(r15):+.3f}")
    if m_all:
        print(f"{len(m_all)}-DOF mean (all extracted): MAE={sum(m_all)/len(m_all):.2f}°  "
              f"cMAE={sum(c_all)/len(c_all):.2f}°  r={sum(r_all)/len(r_all):+.3f}")


# --- CLI ---------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movalytics.validate")
    parser.add_argument("bundle", type=Path,
                        help="path to the local validation bundle.")
    parser.add_argument("loso_report", type=Path,
                        help="path to the LOSO orchestrator output JSON.")
    parser.add_argument("--camera", default="Cam1",
                        help="camera view to score (default: Cam1).")
    parser.add_argument("--include-jumps", action="store_true",
                        help="include drop-jump activities in the envelope "
                             "(default: exclude, matching the paper's matched "
                             "envelope).")
    parser.add_argument("--output", type=Path,
                        default=Path("validation_envelope.json"),
                        help="output JSON path.")
    args = parser.parse_args(argv)

    bundle = Bundle.open(args.bundle)
    loso_report = json.loads(args.loso_report.read_text())
    exclude = () if args.include_jumps else ("drop_jump",)
    rows = validate(bundle, loso_report, camera=args.camera,
                    exclude_activities=exclude)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2))
    print(f"[validate] wrote {args.output}", flush=True)
    _print_table(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
