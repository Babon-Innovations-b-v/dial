"""GEM-X output `.npz` files → `rotations.parquet` rows.

Each `.npz` carries one trial's per-frame per-segment world rotation
matrices and the body's rest in the format `tools/run_gemx.py` and
`dial from-soma` produce — the same schema `dial extract` consumes. A row
is one joint's `R_motion = R_local · R_rest_local⁻¹` (the pelvis: its rest
removed and its heading stripped), built by the extraction's own step 1,
so the calibration decodes exactly the matrices `dial extract` decodes.

Public surface:

- `read_npz(path, subject_id, sequence_id, camera)` → list of dicts ready
  to concat into `rotations.parquet`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dial.kinematics.extract import _motion_matrices_per_joint


def read_npz(path: Path, subject_id: int, sequence_id: str, camera: str) -> list[dict]:
    """Read a GEM-X `.npz` and emit one `rotations.parquet` row per (frame, joint) of its `R_motion`.

    Expected `.npz` contents:
      frame_idx        : (T,)         int
      joint_names      : (J,)         str   — SOMA segment names
      global_rots      : (T, J, 3, 3) float — world-frame segment rotations
      rest_global_rots : (J, 3, 3)    float — the body's own rest-pose world rotations

    NaN frames are dropped (the bundle reader interpolates over gaps downstream).
    """
    with np.load(path, allow_pickle=False) as blob:
        frame_idx = blob["frame_idx"]
        joint_names = [str(name) for name in blob["joint_names"]]
        motions, _ = _motion_matrices_per_joint(np.asarray(blob["global_rots"], float),
                                                np.asarray(blob["rest_global_rots"], float), joint_names)
    out: list[dict] = []
    for joint, mats in motions.items():
        for t, mat in enumerate(mats):
            if np.isnan(mat).any():
                continue
            out.append({
                "subject_id":  subject_id,
                "sequence_id": sequence_id,
                "camera":      camera,
                "frame_idx":   int(frame_idx[t]),
                "joint":       joint,
                "r00": float(mat[0, 0]), "r01": float(mat[0, 1]), "r02": float(mat[0, 2]),
                "r10": float(mat[1, 0]), "r11": float(mat[1, 1]), "r12": float(mat[1, 2]),
                "r20": float(mat[2, 0]), "r21": float(mat[2, 1]), "r22": float(mat[2, 2]),
            })
    return out
