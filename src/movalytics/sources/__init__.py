"""Source-format adapters for the bundle builder.

Each adapter handles one file format → one row stream. New body model
= one new module here. Movalytics does not parse reference-angle
formats (e.g. OpenSim `.mot`); reference angles arrive in the
canonical CSV schema documented in `docs/calibrate.md`.

Public surface:

- `gemx.read_npz(path, subject_id, sequence_id, camera)`
  → list of `rotations.parquet` rows.
- `csv.read_gt_dir(path)` → list of `gt_angles.parquet` rows.
- `csv.read_rotations_dir(path)` → list of `rotations.parquet` rows.

Row schemas: see `docs/calibrate.md`.
"""
from movalytics.sources import csv, gemx

__all__ = ["csv", "gemx"]
