"""Render the single 15-DOF non-jumping matched-envelope waveform figure.

Reuses movalytics' own extraction, lag-fit, cycle detection, time-normalisation,
and pooled metrics (so it stays paper-consistent), but pools the three
non-jumping activities (walking, squats, sit-to-stand) into one figure over the
15 OpenCap-comparable DOFs (OPENCAP_15), Cam1, with soma_gemx_v14.

Reproduces the paper's main-text Figure 1 (the matched-envelope headline). Get a
GEM-X bundle first (babon: `test_db.sh up` then
`python -m engine.test.publications.export_bundle 550bd02922dc <dir>
--cameras Cam1 --cohorts walking,squats,sit_to_stand`), then render locally:

Usage:
    .venv/bin/python tools/matched_envelope/matched_envelope.py <bundle_dir> <out.png>
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from movalytics.validation.bundle import Bundle, activity_for
from movalytics.validation.waveforms import (
    _extract_trial_signals, detect_cycle_boundaries, time_normalize,
    pool_metrics, shift_signal, CYCLE_PROMINENCE, N_SAMPLES,
)
from movalytics.validation.validate import best_lag_pooled, SYNC_DOFS, OPENCAP_15
from movalytics.calibrations import load_calibration

CAMERA = "Cam1"
NONJUMP = ("walking", "squats", "sit_to_stand")
CALIB = "soma_gemx_v14"
GRID_COLS = 5

# OPENCAP_15 entries are "joint/dof"; keep Table B1 order/labels.
MATCHED = [tuple(k.split("/")) for k in OPENCAP_15]
LABELS = {
    ("ankle_R", "flexion"): "Ankle flex/ext R", ("ankle_L", "flexion"): "Ankle flex/ext L",
    ("knee_R", "flexion"): "Knee flex/ext R",   ("knee_L", "flexion"): "Knee flex/ext L",
    ("hip_R", "flexion"): "Hip flex/ext R",     ("hip_L", "flexion"): "Hip flex/ext L",
    ("hip_R", "adduction"): "Hip add/abd R",    ("hip_L", "adduction"): "Hip add/abd L",
    ("hip_R", "rotation"): "Hip rotation R",    ("hip_L", "rotation"): "Hip rotation L",
    ("pelvis", "flexion"): "Pelvis tilt",       ("pelvis", "adduction"): "Pelvis list",
    ("trunk", "flexion"): "Trunk flex/ext",     ("trunk", "adduction"): "Trunk lateral bend",
    ("trunk", "rotation"): "Trunk rotation",
}
# Order the grid the way Table B1 lists them.
GRID_ORDER = [
    ("ankle_R", "flexion"), ("ankle_L", "flexion"),
    ("knee_R", "flexion"), ("knee_L", "flexion"),
    ("hip_R", "flexion"), ("hip_L", "flexion"),
    ("hip_R", "adduction"), ("hip_L", "adduction"),
    ("hip_R", "rotation"), ("hip_L", "rotation"),
    ("pelvis", "flexion"), ("pelvis", "adduction"),
    ("trunk", "flexion"), ("trunk", "adduction"), ("trunk", "rotation"),
]
MATCHED_SET = set(MATCHED)


def gather(bundle, mapping):
    waveforms = defaultdict(list)
    raw_cycles = defaultdict(list)
    trials = bundle.trials(camera=CAMERA)
    print(f"[matched] {len(trials)} {CAMERA} trials", flush=True)
    for ti, row in enumerate(trials.itertuples(index=False)):
        sub = int(row.subject_id)
        seq = row.sequence_id
        act = activity_for(seq)
        if act not in NONJUMP:
            continue
        td = _extract_trial_signals(bundle, sub, seq, CAMERA, mapping)
        if not td:
            continue
        sync = [td[k] for k in SYNC_DOFS if k in td]
        if not sync:
            continue
        lag = best_lag_pooled(sync)
        aligned = {k: (p, shift_signal(g, lag)) for k, (p, g) in td.items()}
        if act in CYCLE_PROMINENCE and ("knee_R", "flexion") in aligned:
            _, gtr = aligned[("knee_R", "flexion")]
            gc = gtr.copy()
            gc[~np.isfinite(gc)] = np.nanmean(gc)
            bnds = detect_cycle_boundaries(gc, CYCLE_PROMINENCE[act])
        else:
            n = len(next(iter(aligned.values()))[0])
            bnds = [(0, n)]
        for a, b in bnds:
            for (joint, dof), (p, g) in aligned.items():
                if (joint, dof) not in MATCHED_SET:
                    continue
                ps, gs = p[a:b], g[a:b]
                m = np.isfinite(ps) & np.isfinite(gs)
                if m.sum() < 10:
                    continue
                pn = time_normalize(ps[m] if not m.all() else ps)
                gn = time_normalize(gs[m] if not m.all() else gs)
                if pn is None or gn is None:
                    continue
                if not (np.isfinite(pn).all() and np.isfinite(gn).all()):
                    continue
                waveforms[(joint, dof)].append((pn, gn))
                raw_cycles[(joint, dof)].append((ps[m], gs[m]))
        if (ti + 1) % 30 == 0:
            print(f"  {ti+1}/{len(trials)}", flush=True)
    return waveforms, raw_cycles


def render(waveforms, raw_cycles, out_path):
    n_rows = (len(GRID_ORDER) + GRID_COLS - 1) // GRID_COLS
    fig, axes = plt.subplots(n_rows, GRID_COLS, figsize=(16, 3.0 * n_rows + 0.8),
                             sharex=True, squeeze=False)
    fig.suptitle(
        "Matched envelope: 15 OpenCap-comparable joint angles, non-jumping "
        "activities, single oblique camera (Cam1) — predicted (orange) vs "
        "reference (black), mean ± SD across cycles",
        fontsize=13,
    )
    t = np.linspace(0, 100, N_SAMPLES)
    for i, (joint, dof) in enumerate(GRID_ORDER):
        ax = axes[i // GRID_COLS, i % GRID_COLS]
        label = LABELS[(joint, dof)]
        pairs = waveforms.get((joint, dof), [])
        if len(pairs) < 2:
            ax.set_title(label, fontsize=9)
            ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
            ax.set_xticks([]); ax.set_yticks([]); continue
        preds = np.array([p for p, _ in pairs])
        gts = np.array([g for _, g in pairs])
        n_cyc = preds.shape[0]
        pm, ps = preds.mean(0), preds.std(0)
        gm, gs = gts.mean(0), gts.std(0)
        ax.fill_between(t, gm - gs, gm + gs, color="black", alpha=0.15, linewidth=0)
        ax.plot(t, gm, color="black", linewidth=1.4)
        ax.fill_between(t, pm - ps, pm + ps, color="tab:orange", alpha=0.25, linewidth=0)
        ax.plot(t, pm, color="tab:orange", linewidth=1.4)
        pooled = pool_metrics(raw_cycles[(joint, dof)])
        if pooled is None:
            ax.set_title(f"{label}  n={n_cyc}", fontsize=8)
        else:
            ax.set_title(f"{label}\nr={pooled['r']:+.2f}  MAE={pooled['mae']:.1f}°  "
                         f"cMAE={pooled['cmae']:.1f}°  n={n_cyc}", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.25, linewidth=0.5)
    for ax in axes.flat[len(GRID_ORDER):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("% of cycle", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("angle (°)", fontsize=9)
    handles = [Line2D([0], [0], color="black", linewidth=1.4, label="reference"),
               Line2D([0], [0], color="tab:orange", linewidth=1.4, label="predicted")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.97),
               fontsize=10, framealpha=0.9)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}", flush=True)


def main():
    bundle_dir, out_path = sys.argv[1], sys.argv[2]
    bundle = Bundle.open(Path(bundle_dir))
    mapping = load_calibration(CALIB)
    waveforms, raw_cycles = gather(bundle, mapping)
    render(waveforms, raw_cycles, out_path)


if __name__ == "__main__":
    main()
