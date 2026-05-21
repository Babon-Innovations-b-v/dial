"""GEM-X output `.npz` files → `rotations.parquet` rows.

Each `.npz` carries one trial's per-frame per-segment rotation
matrices in the format `tools/run_gemx.py` produces — the same
schema `movalytics extract` consumes. We map the SOMA segment names
to the canonical joint vocabulary the bundle uses.

Public surface:

- `read_npz(path, subject_id, sequence_id, camera, soma_to_canonical=None)`
  → list of dicts ready to concat into `rotations.parquet`.
- `SOMA_TO_CANONICAL` — default segment-name → canonical-joint map.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


# SOMA child-segment name → canonical joint name. Inverse of the
# `_JOINT_PAIRS` table used by the runtime extraction.
SOMA_TO_CANONICAL: dict[str, str] = {
    "Hips":         "pelvis",
    "Spine1":       "trunk",
    "RightLeg":     "hip_R",
    "LeftLeg":      "hip_L",
    "RightShin":    "knee_R",
    "LeftShin":     "knee_L",
    "RightFoot":    "ankle_R",
    "LeftFoot":     "ankle_L",
    "RightArm":     "shoulder_R",
    "LeftArm":      "shoulder_L",
    "RightForeArm": "elbow_R",
    "LeftForeArm":  "elbow_L",
}


def read_npz(path: Path, subject_id: int, sequence_id: str, camera: str,
             soma_to_canonical: dict[str, str] | None = None) -> list[dict]:
    """Read GEM-X `.npz` and emit `rotations.parquet` rows.

    Expected `.npz` contents (the `tools/run_gemx.py` schema, which is
    also what `movalytics extract` consumes — one file, two readers):
      frame_idx        : (T,)         int
      joint_names      : (J,)         str   — SOMA segment names
      global_rots      : (T, J, 3, 3) float — world-frame segment rotations
      rest_global_rots : (J, 3, 3)    float — rest-pose world rotations (ignored here)

    Segments not in `soma_to_canonical` are silently skipped. NaN
    frames are dropped (the bundle reader interpolates over gaps
    downstream). `rest_global_rots` is not consumed by the bundle —
    the calibration pipeline reads world transforms only — but is kept
    in the `.npz` so the same file feeds `movalytics extract` directly.
    """
    m = soma_to_canonical or SOMA_TO_CANONICAL
    blob = np.load(path, allow_pickle=False)
    frame_idx = blob["frame_idx"]
    joint_names = list(blob["joint_names"])
    rotations = blob["global_rots"]
    out: list[dict] = []
    for j, soma_name in enumerate(joint_names):
        canonical = m.get(soma_name)
        if canonical is None:
            continue
        R = rotations[:, j]
        for t in range(len(frame_idx)):
            mat = R[t]
            if np.isnan(mat).any():
                continue
            out.append({
                "subject_id":  subject_id,
                "sequence_id": sequence_id,
                "camera":      camera,
                "frame_idx":   int(frame_idx[t]),
                "joint":       canonical,
                "r00": float(mat[0, 0]), "r01": float(mat[0, 1]), "r02": float(mat[0, 2]),
                "r10": float(mat[1, 0]), "r11": float(mat[1, 1]), "r12": float(mat[1, 2]),
                "r20": float(mat[2, 0]), "r21": float(mat[2, 1]), "r22": float(mat[2, 2]),
            })
    return out
