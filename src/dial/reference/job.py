"""Read a SOMA clip in MOTOR's job format and give its reference angles.

job.json: {"rate", "people": [{"name", "rig": {"names", "bind"}, "segments", "targets"}]}, where `targets` is an
.npz holding `world` (frames x segments x 4 x 4, metres, Y up) and the body's mesh at its bind (`points`, `faces`,
SOMA's LOD-low topology). That is the format SOMA bodies reach MOTOR in, Kimodo's clips included.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dial.reference.angles import as_gt_rows, reference_angles
from dial.reference.frames import turns


def job_reference(job_path: str | Path, subject_id: int, sequence_id: str, person: str | None = None
                  ) -> pd.DataFrame:
    """One person's reference angles from a MOTOR job, as canonical ground-truth rows."""
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    people = job["people"]
    found = next((one for one in people if person is None or one["name"] == person), None)
    if found is None:
        raise KeyError(f"no person {person!r} in {job_path}; it holds {[one['name'] for one in people]}")
    targets_path = Path(found["targets"])
    if not targets_path.is_absolute():
        targets_path = job_path.parent / targets_path
    with np.load(targets_path) as targets:
        worlds, points, faces = targets["world"], targets["points"], targets["faces"]
    rig = found["rig"]
    body_turns = turns(rig["names"], np.asarray(rig["bind"], float), points, faces)
    angles = reference_angles(found["segments"], worlds, body_turns, float(job["rate"]))
    return as_gt_rows(angles, subject_id, sequence_id)
