"""Three-phase calibration: fit a Mapping from a validation bundle.

The three phases match the paper's §2.3:

  **Phase 1 — axis ordering and sign.**
    Per (joint, clinical joint angle), pick the axis ordering, the
    component index that selects one of the three decomposition outputs,
    and the per-side sign for bilateral joints. Picked by exhaustive
    discrete search; the configuration maximising the per-joint summed
    Pearson r against the reference wins.

  **Phase 2 — axis refinement.**
    Refine the three rotation axes per joint base. The body-frame axes
    from Phase 1 are perturbed continuously via L-BFGS-B on 6 tangent-
    plane parameters, capped at ~57° tilt so the axis triplet stays a
    non-degenerate basis.

  **Phase 3 — weights and offset.**
    Per (joint, clinical joint angle), determine the three projection
    weights and the offset that close the residual amplitude mismatch
    and the rest-pose vs clinical-neutral offset. The offset is fixed to
    the documented geometric value for joints whose rest pose nearly
    coincides with the clinical neutral; otherwise it is fit alongside
    the weights.

Sync alignment between predicted and reference is by `frame_idx`
intersection plus a per-trial knee-anchor lag fit (a calibration-
internal helper); the matched-envelope §2.4 pooled-lag fit across all
sync DOFs lives in `signals.lag.best_lag_pooled` and is used by
validation.

Public surface:

- `calibrate(bundle, cohort=None, held_out_subject=None)` — full
  three-phase fit. Returns a JSON-ready payload (schema in
  `movalytics.mapping`). When `held_out_subject` is set, that subject's
  trials are excluded from the fit and scored after the fact against
  the fitted mapping (the LOSO per-fold primitive).
- `CalibrationError` — raised when no data can be loaded.
"""
from movalytics.calibrate.core import CalibrationError, calibrate

__all__ = ["CalibrationError", "calibrate"]
