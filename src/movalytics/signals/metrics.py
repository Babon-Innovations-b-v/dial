"""Step 3 projection + per-trial pooled metrics.

Public surface:

- `apply_dof_calibration(q_raw, dof)` — Step 3 linear projection per
  (joint, clinical joint angle): `θ = sign · (w₁·c₀ + w₂·c₁ + w₃·c₂) + δ`
  using the DOF's calibrated sign / weights / offset. The vector form
  (weights present) takes priority over the legacy scalar form.
- `per_trial_metrics(pred, gt, lag, keep_mask)` — MAE / cMAE / RMSE /
  cRMSE / bias / r for one trial under a lag shift and optional spike
  mask. Returns None when fewer than 50 frames remain after masking.
- `pool_trial_metric(trial_vals, key)` — sample-weighted pool of a
  per-trial scalar metric (mae/cmae/bias) across many trials.
  RMSE-family metrics pool by combining sums-of-squares.
- `pool_cycle_metrics(cycle_pairs)` — pooled r, MAE, cMAE across a
  list of `(pred_cycle, gt_cycle)` raw-signal pairs. Used by the
  Appendix B per-cycle waveform aggregator.
"""
from __future__ import annotations

import numpy as np

from movalytics.signals.lag import apply_lag


def apply_dof_calibration(q_raw: np.ndarray, dof) -> np.ndarray:
    """Project a `(T, 3)` raw decomposition to a clinical angle.

    Two forms supported:

    - Vector (matrix-Phase-3):
      `PRED = sign · (q_raw @ weights) + offset`.
    - Legacy scalar:
      `PRED = scale · sign · q_raw[component_index] + offset`.

    The vector form takes priority when present.
    """
    if dof.weights is not None:
        w = np.asarray(dof.weights, dtype=float)
        return dof.sign * (q_raw @ w) + dof.offset
    return dof.scale * dof.sign * q_raw[:, dof.component_index] + dof.offset


def per_trial_metrics(pred_cal: np.ndarray, gt: np.ndarray, lag: float,
                      keep_mask: np.ndarray | None = None) -> dict | None:
    """Per-trial pooled metrics after lag shift + optional spike mask.

    Returns `None` if fewer than 50 finite frames remain after masking.
    """
    g = apply_lag(gt, lag) if lag != 0 else gt
    m = np.isfinite(pred_cal) & np.isfinite(g)
    if keep_mask is not None:
        m &= keep_mask
    if m.sum() < 50:
        return None
    p, gg = pred_cal[m], g[m]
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


def pool_trial_metric(trial_vals: list[dict], key: str) -> float | None:
    """Sample-weighted pool of a per-trial scalar metric across many trials.

    For RMSE-family keys (`"rmse"`, `"crmse"`), pools by combining
    sums-of-squares. For all other keys, weighted mean.
    """
    vals = [(t[key], t["n"]) for t in trial_vals
            if t[key] is not None and np.isfinite(t[key])]
    if not vals:
        return None
    if key in ("rmse", "crmse"):
        ssq = sum(v ** 2 * n for v, n in vals)
        ntot = sum(n for _, n in vals)
        return float(np.sqrt(ssq / ntot))
    wsum = sum(v * n for v, n in vals)
    ntot = sum(n for _, n in vals)
    return float(wsum / ntot)


def pool_cycle_metrics(cycle_pairs: list[tuple[np.ndarray, np.ndarray]]) -> dict | None:
    """Pooled r / MAE / cMAE across all cycles in a cell.

    `cycle_pairs` is a list of `(pred_cycle, gt_cycle)` raw signal
    tuples (NOT time-normalised; raw frames preserve the per-cycle
    timing weight). Returns `None` if pooled coverage is too sparse or
    either side has zero variance.
    """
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
        "r":        float(np.corrcoef(p, g)[0, 1]),
        "mae":      float(np.mean(np.abs(res))),
        "cmae":     float(np.mean(np.abs(cen))) if cen.size else float("nan"),
        "n_cycles": len(cycle_pairs),
    }
