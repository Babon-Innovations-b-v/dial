"""Generic per-trial CSV adapter.

Escape hatch for cohorts whose reference angles or rotation matrices
come from neither OpenSim nor GEM-X. Useful when you've already pre-
processed your data into a plain tabular form.

Public surface:

- `read_gt_dir(path)` → list of `gt_angles.parquet` rows from a
  directory of CSVs with columns
  `subject_id, sequence_id, frame_idx, joint, dof, value_deg`.
- `read_rotations_dir(path)` → list of `rotations.parquet` rows from
  a directory of CSVs with columns
  `subject_id, sequence_id, camera, frame_idx, joint,
   r00, r01, r02, r10, r11, r12, r20, r21, r22`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


_GT_COLS = {"subject_id", "sequence_id", "frame_idx",
            "joint", "dof", "value_deg"}
_ROT_COLS = ({"subject_id", "sequence_id", "camera", "frame_idx", "joint"}
             | {f"r{i}{j}" for i in range(3) for j in range(3)})


def _read_dir(path: Path, required: set[str]) -> list[dict]:
    rows: list[dict] = []
    for csv_path in sorted(path.glob("*.csv")):
        df = pd.read_csv(csv_path)
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{csv_path}: missing columns {missing}")
        rows.extend(df.to_dict(orient="records"))
    return rows


def read_gt_dir(path: Path) -> list[dict]:
    """Read all `*.csv` under `path` as `gt_angles.parquet` rows."""
    return _read_dir(path, _GT_COLS)


def read_rotations_dir(path: Path) -> list[dict]:
    """Read all `*.csv` under `path` as `rotations.parquet` rows."""
    return _read_dir(path, _ROT_COLS)
