"""Appendix B waveform figures: per-DOF cycle-aligned curves.

For each activity (walking, squats, sit-to-stand, drop-jump), produces
a 5×5 grid of subplots — one per clinical DOF — showing the predicted
curve (orange) over the reference curve (black), mean ± SD across
cycles on the matched envelope (single oblique camera). Each subplot
title carries the pooled Pearson r, MAE, and centred MAE across all
cycles in that cell, computed on the raw lag-aligned signal pre-
time-normalisation.

Cycle detection peaks on reference knee_R flexion. Walking trials that
contain only one stride (most of the OpenCap cohort's walking clips)
fall back to a single whole-trial cycle. Drop-jump trials, which are
not cyclic, are time-normalised over the trial duration.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.signal import butter, filtfilt, find_peaks
from scipy.spatial.transform import Rotation

from movalytics.validation.bundle import Bundle, activity_for
from movalytics.kinematics.decompose import (
    decompose_custom_axes,
    decompose_swing_twist,
)
from movalytics.mapping import Mapping, load_mapping
from movalytics.validation.validate import apply_dof_calibration, best_lag_pooled, SYNC_DOFS


N_SAMPLES = 100
LOWPASS_HZ = 6.0
ASSUMED_FS_HZ = 100.0
MIN_CYCLE_FRAMES = 30
MAX_CYCLE_FRAMES = 250

# DOFs in the order they appear on the 5×5 figure grid.
DOFS = [
    ("ankle_R", "flexion"),     ("ankle_L", "flexion"),
    ("ankle_R", "adduction"),   ("ankle_L", "adduction"),
    ("knee_R", "flexion"),      ("knee_L", "flexion"),
    ("hip_R", "flexion"),       ("hip_L", "flexion"),
    ("hip_R", "adduction"),     ("hip_L", "adduction"),
    ("hip_R", "rotation"),      ("hip_L", "rotation"),
    ("pelvis", "flexion"),      ("pelvis", "adduction"),
    ("trunk", "flexion"),       ("trunk", "adduction"),
    ("trunk", "rotation"),
    ("shoulder_R", "flexion"),  ("shoulder_L", "flexion"),
    ("shoulder_R", "adduction"),("shoulder_L", "adduction"),
    ("shoulder_R", "rotation"), ("shoulder_L", "rotation"),
    ("elbow_R", "flexion"),     ("elbow_L", "flexion"),
]

ACTIVITY_TITLES = {
    "walking": "Walking",
    "squats": "Squats",
    "sit_to_stand": "Sit-to-Stand",
    "drop_jump": "Drop Jump",
}

# Peak-detection prominence per cyclic activity. Drop-jump is non-cyclic
# (whole-trial normalisation), so it has no entry here.
CYCLE_PROMINENCE = {"walking": 15.0, "squats": 40.0, "sit_to_stand": 30.0}


# ---------- signal helpers --------------------------------------------------

def lowpass(values: np.ndarray, fs: float = ASSUMED_FS_HZ,
            cutoff: float = LOWPASS_HZ, order: int = 2) -> np.ndarray:
    valid = np.isfinite(values)
    if valid.sum() < 4:
        return values.copy()
    b, a = butter(order, cutoff / (fs * 0.5), btype="low")
    out = values.copy()
    out[valid] = filtfilt(b, a, values[valid])
    return out


def shift_signal(values: np.ndarray, lag: float) -> np.ndarray:
    """Shift `values` by `lag` samples via linear interpolation."""
    if lag == 0:
        return values.copy()
    n = len(values)
    x = np.arange(n, dtype=float)
    xq = x + lag
    inside = (xq >= 0) & (xq <= n - 1)
    out = np.full(n, np.nan)
    if inside.any():
        out[inside] = np.interp(xq[inside], x, values)
    return out


def detect_cycle_boundaries(signal: np.ndarray, prominence: float,
                            min_dist: int = MIN_CYCLE_FRAMES,
                            ) -> list[tuple[int, int]]:
    """Find consecutive cycle boundaries from peaks on the reference signal.

    Returns a list of `(start, end)` frame index pairs. Falls back to a
    single whole-trial cycle when fewer than two peaks are found, which
    is the common case for short single-stride walking clips.
    """
    peaks, _ = find_peaks(signal, prominence=prominence, distance=min_dist)
    if len(peaks) >= 2:
        out: list[tuple[int, int]] = []
        for i in range(len(peaks) - 1):
            a, b = peaks[i], peaks[i + 1]
            if MIN_CYCLE_FRAMES <= (b - a) <= MAX_CYCLE_FRAMES:
                out.append((a, b))
        if out:
            return out
    if MIN_CYCLE_FRAMES <= len(signal) <= MAX_CYCLE_FRAMES * 2:
        return [(0, len(signal))]
    return []


def time_normalize(values: np.ndarray, n_out: int = N_SAMPLES) -> np.ndarray | None:
    n = len(values)
    if n < 2:
        return None
    t = np.linspace(0, 1, n)
    grid = np.linspace(0, 1, n_out)
    return np.interp(grid, t, values)


def pool_metrics(cycle_pairs: list[tuple[np.ndarray, np.ndarray]]) -> dict | None:
    """Pooled r / MAE / cMAE across all cycles in a cell."""
    if not cycle_pairs:
        return None
    all_p = np.concatenate([p for p, _ in cycle_pairs])
    all_g = np.concatenate([g for _, g in cycle_pairs])
    m = np.isfinite(all_p) & np.isfinite(all_g)
    if m.sum() < 20:
        return None
    p, g = all_p[m], all_g[m]
    if p.std() < 1e-6 or g.std() < 1e-6:
        return None
    res = p - g
    cen_parts: list[np.ndarray] = []
    for pred_c, gt_c in cycle_pairs:
        mc = np.isfinite(pred_c) & np.isfinite(gt_c)
        if mc.sum() < 5:
            continue
        rc = pred_c[mc] - gt_c[mc]
        cen_parts.append(rc - rc.mean())
    cen = np.concatenate(cen_parts) if cen_parts else np.array([])
    return {
        "r":    float(np.corrcoef(p, g)[0, 1]),
        "mae":  float(np.mean(np.abs(res))),
        "cmae": float(np.mean(np.abs(cen))) if cen.size else float("nan"),
        "n_cycles": len(cycle_pairs),
    }


# ---------- per-trial signal extraction -------------------------------------

def _extract_trial_signals(bundle: Bundle, sub: int, seq: str, camera: str,
                           mapping: Mapping) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Apply the calibration to a trial's rotations, return {(joint, dof): (pred, gt)}.

    Both signals are 6 Hz low-pass filtered on a common frame grid. GT
    is not lag-shifted yet; the caller does that after the pooled lag
    fit.
    """
    out: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    by_joint: dict[str, list[str]] = defaultdict(list)
    for joint, dof_name in DOFS:
        by_joint[joint].append(dof_name)

    # Per-joint rotation reads (one DB-equivalent read per joint).
    pred_iter = bundle.iter_pred_matrices(subject_filter={sub}, camera=camera)
    pred_by_joint: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for _trial_key, _sub, _seq, joint, (frames, mats) in pred_iter:
        if _seq != seq:
            continue
        if joint in by_joint:
            pred_by_joint[joint] = (frames, mats)

    # GT for this trial.
    gt_index = bundle.load_gt_per_trial(subject_filter={sub})
    gt_for_trial = gt_index.get((sub, seq), {})

    for joint, dof_names in by_joint.items():
        if joint not in mapping.joints or joint not in pred_by_joint:
            continue
        f_p, mats = pred_by_joint[joint]
        jm = mapping.joints[joint]
        finite = ~np.isnan(mats).any(axis=(1, 2))
        if not finite.any():
            continue
        R_clean = mats[finite]
        if jm.axes is not None:
            e1, e2, e3 = (np.asarray(a, dtype=float) for a in jm.axes)
            # Decode with the SAME decomposition the table was fit with.
            if jm.decomposition == "swing_twist":
                q_rad = decompose_swing_twist(R_clean, e1, e2, e3)
            else:
                q_rad = decompose_custom_axes(R_clean, e1, e2, e3)
        else:
            q_rad = Rotation.from_matrix(R_clean).as_euler(jm.order)
        q_deg = np.full((len(mats), 3), np.nan)
        q_deg[finite] = np.degrees(q_rad)

        for dof in jm.dofs:
            if dof.name not in dof_names:
                continue
            if dof.informational or dof.source == "com_yaw":
                continue
            pred_raw = apply_dof_calibration(q_deg, dof)
            pred_smoothed = lowpass(pred_raw)
            gt_pair = gt_for_trial.get((joint, dof.name))
            if gt_pair is None:
                continue
            f_g, gt = gt_pair
            gt_smoothed = lowpass(gt.astype(float))
            common = np.intersect1d(f_p, f_g)
            if len(common) < 50:
                continue
            ip = np.searchsorted(f_p, common)
            ig = np.searchsorted(f_g, common)
            out[(joint, dof.name)] = (pred_smoothed[ip], gt_smoothed[ig])
    return out


# ---------- main driver -----------------------------------------------------

def generate_figures(bundle: Bundle, mapping: Mapping | None,
                     camera: str,
                     output_dir: Path,
                     activities: tuple[str, ...] = (
                         "walking", "squats", "sit_to_stand", "drop_jump"),
                     fold_mappings: dict[int, Mapping] | None = None,
                     ) -> None:
    """Generate one PNG per activity into `output_dir`.

    Filenames: `waveforms_<activity>.png`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_index = bundle.trials(camera=camera)
    print(f"[waveforms] {len(trials_index)} {camera} trials", flush=True)

    waveforms: dict[tuple[str, str, str], list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    raw_cycles: dict[tuple[str, str, str], list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)

    for ti, row in enumerate(trials_index.itertuples(index=False)):
        sub_id = int(row.subject_id)
        seq = row.sequence_id
        act = activity_for(seq)
        if act not in activities:
            continue
        # Per-fold (held-out) calibration when a loso report was supplied;
        # otherwise the single full-cohort mapping.
        m = fold_mappings.get(sub_id) if fold_mappings is not None else mapping
        if m is None:
            continue
        trial_data = _extract_trial_signals(bundle, sub_id, seq, camera, m)
        if not trial_data:
            continue

        # Pooled lag fit on the sync DOFs.
        sync_chans = [trial_data[k] for k in SYNC_DOFS if k in trial_data]
        if not sync_chans:
            continue
        lag = best_lag_pooled(sync_chans)

        # Apply lag to GT (shift gt to align with pred).
        aligned = {k: (p, shift_signal(g, lag)) for k, (p, g) in trial_data.items()}

        # Cycle detection on lag-aligned reference knee_R/flex.
        if act in CYCLE_PROMINENCE and ("knee_R", "flexion") in aligned:
            _, gt_ref = aligned[("knee_R", "flexion")]
            gt_clean = gt_ref.copy()
            gt_clean[~np.isfinite(gt_clean)] = np.nanmean(gt_clean)
            boundaries = detect_cycle_boundaries(gt_clean, CYCLE_PROMINENCE[act])
        else:
            n = len(next(iter(aligned.values()))[0])
            boundaries = [(0, n)]
        if not boundaries:
            continue

        for a, b in boundaries:
            for (joint, dof), (p, g) in aligned.items():
                pseg = p[a:b]
                gseg = g[a:b]
                m = np.isfinite(pseg) & np.isfinite(gseg)
                if m.sum() < 10:
                    continue
                pn = time_normalize(pseg[m] if not m.all() else pseg)
                gn = time_normalize(gseg[m] if not m.all() else gseg)
                if pn is None or gn is None:
                    continue
                if not (np.isfinite(pn).all() and np.isfinite(gn).all()):
                    continue
                waveforms[(act, joint, dof)].append((pn, gn))
                raw_cycles[(act, joint, dof)].append((pseg[m], gseg[m]))

        if (ti + 1) % 30 == 0:
            n_pairs = sum(len(v) for v in waveforms.values())
            print(f"  processed {ti+1}/{len(trials_index)} trials; "
                  f"{n_pairs} cycle-DOF pairs", flush=True)

    n_pairs = sum(len(v) for v in waveforms.values())
    print(f"[waveforms] aggregated {n_pairs} cycle-DOF pairs", flush=True)

    for act in activities:
        fig, axes = plt.subplots(5, 5, figsize=(20, 16), sharex=True)
        fig.suptitle(
            f"{ACTIVITY_TITLES.get(act, act)}: per-DOF cycle-aligned "
            f"waveforms — predicted (orange) vs reference (black), "
            f"mean ± SD across cycles ({camera})",
            fontsize=14,
        )
        for i, (joint, dof) in enumerate(DOFS):
            ax = axes[i // 5, i % 5]
            key = (act, joint, dof)
            if key not in waveforms or len(waveforms[key]) < 2:
                ax.set_title(f"{joint} {dof}", fontsize=9)
                ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                        transform=ax.transAxes, fontsize=10, color="gray")
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            preds = np.array([w[0] for w in waveforms[key]])
            gts = np.array([w[1] for w in waveforms[key]])
            n_cyc = preds.shape[0]
            t = np.linspace(0, 100, N_SAMPLES)
            p_mean, p_sd = preds.mean(axis=0), preds.std(axis=0)
            g_mean, g_sd = gts.mean(axis=0), gts.std(axis=0)
            ax.fill_between(t, g_mean - g_sd, g_mean + g_sd,
                            color="black", alpha=0.15, linewidth=0)
            ax.plot(t, g_mean, color="black", linewidth=1.4, label="reference")
            ax.fill_between(t, p_mean - p_sd, p_mean + p_sd,
                            color="tab:orange", alpha=0.25, linewidth=0)
            ax.plot(t, p_mean, color="tab:orange", linewidth=1.4, label="predicted")
            pooled = pool_metrics(raw_cycles[key])
            if pooled is None:
                ax.set_title(f"{joint} {dof}  n={n_cyc}", fontsize=8)
            else:
                ax.set_title(
                    f"{joint} {dof}\n"
                    f"r={pooled['r']:+.2f}  MAE={pooled['mae']:.1f}°  "
                    f"cMAE={pooled['cmae']:.1f}°  n={n_cyc}",
                    fontsize=8,
                )
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.25, linewidth=0.5)
        for ax in axes[-1, :]:
            xlabel = "% of cycle" if act != "drop_jump" else "% of trial"
            ax.set_xlabel(xlabel, fontsize=9)
        for ax in axes[:, 0]:
            ax.set_ylabel("angle (°)", fontsize=9)
        handles = [
            Line2D([0], [0], color="black",     linewidth=1.4, label="reference"),
            Line2D([0], [0], color="tab:orange", linewidth=1.4, label="predicted"),
        ]
        fig.legend(handles=handles, loc="upper right",
                   bbox_to_anchor=(0.98, 0.965), fontsize=10, framealpha=0.9)
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        out_path = output_dir / f"waveforms_{act}.png"
        plt.savefig(out_path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {out_path}", flush=True)

    print("[waveforms] done", flush=True)


# ---------- CLI -------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movalytics.waveforms")
    parser.add_argument("bundle", type=Path,
                        help="path to the local validation bundle.")
    parser.add_argument("--calibration", default=None,
                        help="name of a registered calibration "
                             "(see `movalytics list-calibrations`). "
                             "Defaults to the package default calibration.")
    parser.add_argument("--mapping", type=Path, default=None,
                        help="explicit path to a calibration JSON. "
                             "Mutually exclusive with --calibration.")
    parser.add_argument("--loso-report", type=Path, default=None,
                        help="apply the per-fold LOSO calibration (held-out per "
                             "subject) from a stored loso report, reusing the fit "
                             "instead of a single full-cohort mapping. Matches the "
                             "validate methodology. Mutually exclusive with "
                             "--mapping / --calibration.")
    parser.add_argument("--camera", default="Cam1",
                        help="camera view to plot (default: Cam1).")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("waveforms"),
                        help="output directory for the PNG figures.")
    parser.add_argument("--activities", default="walking,squats,sit_to_stand,drop_jump",
                        help="comma-separated activity buckets to plot.")
    args = parser.parse_args(argv)

    if sum(bool(x) for x in (args.calibration, args.mapping, args.loso_report)) > 1:
        raise SystemExit("--calibration, --mapping and --loso-report are mutually exclusive")
    bundle = Bundle.open(args.bundle)
    activities = tuple(a.strip() for a in args.activities.split(",") if a.strip())

    if args.loso_report:
        import json as _json
        from movalytics.mapping import _from_json
        report = _json.loads(args.loso_report.read_text())
        folds = report.get("folds", {})
        if not folds:
            raise SystemExit("loso report has no 'folds' entry")
        fold_mappings = {
            int(sub_str): _from_json({
                "method":     payload.get("method", "movalytics-v1"),
                "fit_source": payload.get("fit_source", ""),
                "fit_date":   payload.get("fit_date", ""),
                "joints":     payload["joints"],
            })
            for sub_str, payload in folds.items()
        }
        print(f"[waveforms] per-fold (held-out) calibration: "
              f"{len(fold_mappings)} folds", flush=True)
        generate_figures(bundle, None, args.camera, args.output_dir, activities,
                         fold_mappings=fold_mappings)
        return 0

    from movalytics.calibrations import load_calibration
    mapping = (load_mapping(args.mapping) if args.mapping
               else load_calibration(args.calibration) if args.calibration
               else load_calibration())
    generate_figures(bundle, mapping, args.camera, args.output_dir, activities)
    return 0


if __name__ == "__main__":
    sys.exit(main())
