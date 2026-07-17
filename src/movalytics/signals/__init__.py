"""Per-trial signal-processing primitives shared across calibration and validation.

This package is the seam between "I have predicted and reference angle
time series" and the per-trial metrics the rest of the codebase
consumes. It exists because the same low-pass filter, pooled-lag fit,
spike mask, and pooled-metric routines are needed in three places
(calibration, validation, waveforms); without this seam those helpers
would duplicate.

Public surface:

- `lowpass(values, fps, cutoff_hz=6.0)`               — Butterworth low-pass (paper §2.2 filtering step).
- `apply_lag(signal, lag)`                            — shift a series by a fractional frame lag.
- `best_lag_pooled(channels, max_lag=100, fine=0.1)`  — per-trial pooled-lag temporal alignment across multiple sync channels (paper §2.4).
- `spike_mask(raw, smoothed, thresh_deg=8.0)`         — drop frames whose raw value deviates from its own smoothed version.
- `apply_dof_calibration(q_raw, dof)`                 — Step 3 linear projection per (joint, clinical joint angle).
- `per_trial_metrics(pred, gt, lag, keep_mask)`       — MAE / cMAE / RMSE / cRMSE / r / bias on one trial.
- `pool_trial_metric(trial_vals, key)`                — sample-weighted pool across per-trial scalars.
- `pool_cycle_metrics(cycle_pairs)`                   — pooled r / MAE / cMAE across cycle-aligned (pred, gt) pairs (paper §Appendix B).
"""
from movalytics.signals.filter import lowpass
from movalytics.signals.lag import apply_lag, best_lag_pooled
from movalytics.signals.spike import spike_mask
from movalytics.signals.metrics import (
    apply_dof_calibration,
    per_trial_metrics,
    pool_cycle_metrics,
    pool_trial_metric,
)

__all__ = [
    "apply_dof_calibration",
    "apply_lag",
    "best_lag_pooled",
    "lowpass",
    "per_trial_metrics",
    "pool_cycle_metrics",
    "pool_trial_metric",
    "spike_mask",
]
