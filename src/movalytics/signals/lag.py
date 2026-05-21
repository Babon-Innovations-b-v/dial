"""Per-trial pooled-lag temporal alignment (paper §2.4).

Two operations:

- `apply_lag(signal, lag)` — shift a single series by `lag` frames
  (fractional allowed) via linear interpolation. NaN at edges where
  the shifted index falls off the array.
- `best_lag_pooled(channels, max_lag, fine)` — fit one lag across a
  list of `(pred, gt)` tuples by minimising the pooled centred RMSE.
  This is the matched-envelope sync of paper §2.4: bilateral knee,
  hip, and ankle flexion are pooled as the sync channels; the fitted
  lag is applied to every DOF of the same trial.

Both are NaN-tolerant; both work on signals already on a common frame
grid (so the caller has done the frame-intersection beforehand).
"""
from __future__ import annotations

import numpy as np


def apply_lag(signal: np.ndarray, lag: float) -> np.ndarray:
    """Shift `signal` by `lag` samples via linear interpolation.

    Positive lag means the output index `t` reads from `signal[t+lag]`.
    Out-of-range queries are NaN.
    """
    if lag == 0:
        return signal.copy()
    n = len(signal)
    x = np.arange(n, dtype=float)
    xq = x + lag
    inside = (xq >= 0) & (xq <= n - 1)
    out = np.full(n, np.nan)
    if inside.any():
        out[inside] = np.interp(xq[inside], x, signal)
    return out


def best_lag_pooled(channels: list[tuple[np.ndarray, np.ndarray]],
                    max_lag: int = 100, fine: float = 0.1) -> float:
    """Single lag (in frames) minimising pooled centred RMSE across channels.

    `channels` is a list of `(pred, gt)` tuples already on the same
    frame grid. Searches integer lags in `[-max_lag, +max_lag]`, then
    refines to `fine`-resolution sub-frame steps in the ±1-frame window
    around the best integer lag (parabolic-style refinement).

    Returns the fractional lag in frames that, when applied to GT,
    aligns the channels with PRED in the centred RMSE sense.
    """
    if not channels:
        return 0.0
    n = len(channels[0][0])
    x = np.arange(n, dtype=float)

    def crmse_pooled(L: float) -> float:
        total_ssq = 0.0
        total_n = 0
        for pred, gt in channels:
            if L == 0:
                g = gt
            else:
                xq = x + L
                inside = (xq >= 0) & (xq <= n - 1)
                g = np.full(n, np.nan)
                if inside.any():
                    g[inside] = np.interp(xq[inside], x, gt)
            m = np.isfinite(pred) & np.isfinite(g)
            if m.sum() < 50:
                continue
            r = pred[m] - g[m]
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
    bf = float(b)
    for s in np.arange(b - 1.0, b + 1.0 + fine, fine):
        c = crmse_pooled(float(s))
        if c < bc:
            bc, bf = c, float(s)
    return bf
