"""Validation pipeline: cohort bundle + LOSO + Table 1 + waveforms.

A **validation bundle** is the data carrier — three parquet files
(`index.parquet`, `rotations.parquet`, `gt_angles.parquet`) plus a
README — that pairs a body-model's per-trial rotation matrices with
reference angles from inverse kinematics. Bundles are read by every
module here and by the calibration fit in `movalytics.calibrate`.

Public surface:

- `Bundle` — local-file reader over a validation bundle. Yields
  per-trial rotation matrices and reference angles in shapes the
  pipeline consumes.
- `build_bundle(...)` — assemble a bundle from a directory of GEM-X
  `.npz` files plus reference-angle CSVs.
- `run_loso(...)` — leave-one-subject-out orchestrator. One
  calibrate-fold per subject, aggregated into a single JSON report.
- `validate(...)` — matched-envelope per-DOF aggregator (the paper's
  Table 1: pooled MAE / cMAE / r over a single camera × non-jumping).
- `generate_waveforms(...)` — cycle-aligned per-DOF figures (the
  paper's Appendix B).

Helpers `activity_for` and `joint_base` (string parsers used across
the validation + calibration modules) are also re-exported here so
external consumers don't need to know which submodule they live in.
"""
from movalytics.validation.bundle import Bundle, activity_for, joint_base
from movalytics.validation.bundle_build import build_bundle
from movalytics.validation.loso import run as run_loso
from movalytics.validation.validate import validate
from movalytics.validation.waveforms import generate_figures as generate_waveforms

__all__ = [
    "Bundle",
    "activity_for",
    "joint_base",
    "build_bundle",
    "run_loso",
    "validate",
    "generate_waveforms",
]
