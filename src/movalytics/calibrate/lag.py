"""Per-trial sync alignment between PRED and GT for the calibration pipeline.

Two public helpers:

- `apply_lag(pred, gt, lag)` — interpolate GT onto PRED's frame grid
  under a fractional lag (positive = PRED leads GT). Same shape returned
  for both; out-of-range queries are NaN.
- `trial_lag_knee(joints_data, gt_for_trial, fs_hz)` — bilateral-knee
  cross-correlation lag fit in two passes: coarse-grid cross-corr to
  ±1 frame, parabolic refinement to ~0.01 frame, then sub-sample RMSE
  search over ±1 frame at 0.1-frame steps. Returns the fractional lag
  in frames that aligns GT with PRED.

The lag captures per-trial operator trigger jitter (the moment the
video/mocap recordings actually started, relative to one another),
which is constant within a trial but varies 0.2–0.8 s across trials.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


_LAG_SEARCH_S = 1.0
_LAG_STEP_S = 0.005
_LAG_MIN_OVERLAP = 20


def apply_lag(pred: np.ndarray, gt: np.ndarray,
              lag: float) -> tuple[np.ndarray, np.ndarray]:
    """Align (pred, gt) under the PRED-leads-GT-by-`lag`-frames convention.

    For `lag > 0`, PRED leads GT, so `PRED[t]` is what `GT` will be at
    `t + lag`. Aligns by interpolating GT at `t + lag` (linear, NaN
    outside range). Same shape returned for both arrays. Fractional lag
    is supported. The caller handles the NaN mask + min-length check.
    """
    n = len(pred)
    if n == 0 or n != len(gt):
        return pred, gt
    if lag == 0.0:
        return pred, gt
    x_orig = np.arange(n, dtype=float)
    x_query = x_orig + lag
    inside = (x_query >= 0) & (x_query <= n - 1)
    gt_shifted = np.full(n, np.nan)
    if inside.any():
        gt_shifted[inside] = np.interp(x_query[inside], x_orig, gt)
    return pred, gt_shifted


def trial_lag_knee(joints_data: dict, gt_for_trial: dict,
                   fs_hz: float = 100.0) -> float:
    """Bilateral knee-anchor lag fit; returns fractional lag in frames.

    Strategy:

    1. Coarse-grid cross-correlation on both knee flexion signals at
       integer frame steps over ±1 s (5 ms step at 100 Hz).
    2. Parabolic interpolation of the cross-corr peak's three nearest
       samples → sub-frame integer lag refinement (~0.01 frame).
    3. Sub-sample RMSE search over ±1 frame at 0.1-frame steps. Cross-
       corr max and centred-RMSE min differ slightly on imperfect
       signals; the downstream metric is RMSE-based so RMSE-min is the
       consistent choice. Empirically buys ~0.4° cohort mean on knee.

    Returns 0.0 when neither knee is usable on the trial.
    """
    pred_signals: list[np.ndarray] = []
    gt_signals: list[np.ndarray] = []
    for side in ("knee_R", "knee_L"):
        joint_pair = joints_data.get(side)
        joint_gt = gt_for_trial.get((side, "flexion"))
        if joint_pair is None or joint_gt is None:
            continue
        f_pred, m_knee = joint_pair
        f_gt, v_gt = joint_gt
        common = np.intersect1d(f_pred, f_gt)
        if len(common) < _LAG_MIN_OVERLAP:
            continue
        idx_p = np.searchsorted(f_pred, common)
        idx_g = np.searchsorted(f_gt, common)
        R = m_knee[idx_p]
        finite = ~np.isnan(R).any(axis=(1, 2))
        z = np.full(len(R), np.nan)
        if finite.any():
            dets = np.full(len(R), np.nan)
            dets[finite] = np.linalg.det(R[finite])
            valid = finite & np.isfinite(dets) & (dets > 0.5)
            if valid.any():
                z[valid] = Rotation.from_matrix(R[valid]).as_euler(
                    "zxy", degrees=True)[:, 0]
        valid = ~np.isnan(z)
        if valid.sum() < _LAG_MIN_OVERLAP:
            continue
        pred_s = z[valid]
        gt_s = v_gt[idx_g][valid]
        if pred_s.std() == 0 or gt_s.std() == 0:
            continue
        pred_signals.append(pred_s)
        gt_signals.append(gt_s)
    if not pred_signals:
        return 0.0

    max_lag = int(round(_LAG_SEARCH_S * fs_hz))
    step = max(1, int(round(_LAG_STEP_S * fs_hz)))

    def _corr_at(lag: int) -> float:
        total = 0.0
        for pred, gt in zip(pred_signals, gt_signals):
            n = len(pred)
            if lag >= 0:
                a = gt[lag:]
                b = pred[:n - lag]
            else:
                a = gt[:n + lag]
                b = pred[-lag:]
            if a.size < _LAG_MIN_OVERLAP:
                continue
            a_c = a - a.mean()
            b_c = b - b.mean()
            denom = np.linalg.norm(a_c) * np.linalg.norm(b_c)
            if denom == 0:
                continue
            total += float(np.dot(a_c, b_c) / denom)
        return total

    corr_by_lag: dict[int, float] = {}
    best_r, best_lag = -np.inf, 0
    for lag in range(-max_lag, max_lag + 1, step):
        c = _corr_at(lag)
        corr_by_lag[lag] = c
        if c > best_r:
            best_r, best_lag = c, lag

    # Parabolic interpolation of the cross-corr peak.
    y0 = corr_by_lag.get(best_lag, best_r)
    y_minus = corr_by_lag.get(best_lag - step) or _corr_at(best_lag - step)
    y_plus  = corr_by_lag.get(best_lag + step) or _corr_at(best_lag + step)
    denom = (y_minus - 2.0 * y0 + y_plus)
    lag_parab = float(best_lag)
    if denom < 0.0:
        delta = 0.5 * step * (y_minus - y_plus) / denom
        if -step <= delta <= step:
            lag_parab = float(best_lag + delta)

    # Sub-sample RMSE refinement over ±1 frame at 0.1-frame steps.
    def _rmse_at(lag: float) -> float:
        tot_ssq = 0.0
        tot_n = 0
        for pred, gt in zip(pred_signals, gt_signals):
            n = len(pred)
            x = np.arange(n, dtype=float)
            xq = x + lag
            inside = (xq >= 0) & (xq <= n - 1)
            if inside.sum() < _LAG_MIN_OVERLAP:
                continue
            g_shift = np.interp(xq[inside], x, gt)
            res = pred[inside] - g_shift
            bias = res.mean()
            tot_ssq += float(np.sum((res - bias) ** 2))
            tot_n += int(inside.sum())
        return float("inf") if tot_n == 0 else tot_ssq / tot_n

    best_rmse_ssq = _rmse_at(lag_parab)
    best_subsample_lag = lag_parab
    for delta in np.arange(-1.0, 1.0001, 0.1):
        candidate = lag_parab + float(delta)
        r2 = _rmse_at(candidate)
        if r2 < best_rmse_ssq:
            best_rmse_ssq = r2
            best_subsample_lag = candidate
    return float(best_subsample_lag)
