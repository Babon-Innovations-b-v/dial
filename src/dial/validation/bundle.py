"""Local-file readers for the DIAL validation bundle.

The bundle layout and schema are documented in `docs/calibrate.md`.
This module provides typed iterators and lookups over a local bundle so
the calibration, validation, and waveform tools work without any
database or network dependency.

Reads use pyarrow predicate pushdown to keep each per-trial read fast
even when `rotations.parquet` is 150 M rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from dial.kinematics.rotations import project_so3_batch


# Activities the paper buckets sequence_ids into. The OpenCap LabValidation
# cohort's sequences are prefixed by activity name + a number, e.g.
# "walking1", "squats2", "sit_to_stand1", "drop_jump3".
_ACTIVITY_PREFIXES = {
    "walking":      "walking",
    "squats":       "squats",
    "sit_to_stand": "sit_to_stand",
    "drop_jump":    "drop_jump",
    # The synthetic cohort's clips (Kimodo, SCORE's level 1 case set), after the
    # lab's four so a lab id such as `squats1` still finds its own bucket first.
    **{clip: clip for clip in (
        "kimodo", "rigwalk", "arms_raise", "reach", "squat", "running", "sit_stand", "backward",
        "circle", "jump", "kneel", "lunge", "pickup", "sidestep", "twist")},
}


def activity_for(sequence_id: str) -> str:
    """Return the activity bucket for a sequence id.

    Strips trailing digits to get the activity name. Raises if the
    sequence id does not start with a known activity.
    """
    for activity, prefix in _ACTIVITY_PREFIXES.items():
        if sequence_id.startswith(prefix):
            return activity
    raise ValueError(f"unknown activity for sequence_id: {sequence_id!r}")


def joint_base(joint: str) -> str:
    """Strip the left/right suffix from a joint name.

    `hip_R` → `hip`, `hip_L` → `hip`, `pelvis` → `pelvis`.
    """
    return joint[:-2] if joint.endswith(("_L", "_R")) else joint


@dataclass
class Bundle:
    """Handle to a local validation bundle on disk.

    Lazy: parquet files are not loaded into memory at construction. Each
    method reads with predicate pushdown so memory stays small even on
    the full cohort bundle.
    """
    root: Path

    @classmethod
    def open(cls, path: str | Path) -> "Bundle":
        p = Path(path)
        for required in ("index.parquet", "rotations.parquet", "gt_angles.parquet"):
            if not (p / required).exists():
                raise FileNotFoundError(
                    f"validation bundle missing {required} at {p}"
                )
        return cls(p)

    # --- index -----------------------------------------------------------

    def index(self) -> pd.DataFrame:
        """Full trial index. One row per (subject, sequence, camera).

        Columns: subject_id, sequence_id, camera, activity, n_frames, fps.
        """
        return pq.read_table(self.root / "index.parquet").to_pandas()

    def trials(
        self,
        *,
        cohort: str | None = None,
        subject_filter: set[int] | None = None,
        camera: str | None = None,
    ) -> pd.DataFrame:
        """Filtered trial index.

        Args:
            cohort: activity bucket name (e.g. `"walking"`); None = all.
            subject_filter: subset of subject ids; None = all.
            camera: specific camera label (e.g. `"Cam1"`); None = all.
        """
        df = self.index()
        if cohort is not None:
            df = df[df["activity"] == cohort]
        if subject_filter is not None:
            df = df[df["subject_id"].isin(subject_filter)]
        if camera is not None:
            df = df[df["camera"] == camera]
        return df.reset_index(drop=True)

    # --- rotation matrices ----------------------------------------------

    def iter_pred_matrices(
        self,
        *,
        cohort: str | None = None,
        subject_filter: set[int] | None = None,
        camera: str | None = None,
    ) -> Iterator[tuple[str, int, str, str, tuple[np.ndarray, np.ndarray]]]:
        """Yield `(trial_key, subject_id, sequence_id, joint, (frames, mats))`.

        Mirrors the contract of the production calibration's DB streamer.
        `mats` is shape `(N, 3, 3)` and is SO(3)-projected (closest
        proper rotation matrix in the Frobenius sense), to match the
        runtime's input conditioning.

        `trial_key` is `"{subject}/{sequence}/{camera}"`, a stable
        identifier; only joint-level grouping below it matters for
        calibration math.
        """
        trials = self.trials(cohort=cohort, subject_filter=subject_filter,
                             camera=camera)
        if trials.empty:
            return

        # Build filter for the rotations parquet
        sub_ids = trials["subject_id"].unique().tolist()
        rotations = pq.read_table(
            self.root / "rotations.parquet",
            filters=[("subject_id", "in", sub_ids)],
        ).to_pandas()

        if cohort is not None:
            wanted = set(trials["sequence_id"])
            rotations = rotations[rotations["sequence_id"].isin(wanted)]
        if camera is not None:
            rotations = rotations[rotations["camera"] == camera]

        # Group by (subject, sequence, camera, joint)
        for (sub, seq, cam, joint), grp in rotations.groupby(
            ["subject_id", "sequence_id", "camera", "joint"], sort=False
        ):
            grp = grp.sort_values("frame_idx")
            frames = grp["frame_idx"].to_numpy()
            mats = grp[["r00", "r01", "r02",
                        "r10", "r11", "r12",
                        "r20", "r21", "r22"]].to_numpy().reshape(-1, 3, 3)
            # Drop frames with any NaN
            finite = ~np.isnan(mats).any(axis=(1, 2))
            frames = frames[finite]
            mats = mats[finite]
            if len(mats) < 5:
                continue
            mats = project_so3_batch(mats)
            trial_key = f"sub{sub}/{seq}/{cam}"
            yield (trial_key, int(sub), seq, joint, (frames, mats))

    # --- ground-truth angles --------------------------------------------

    def load_gt_per_trial(
        self,
        *,
        cohort: str | None = None,
        subject_filter: set[int] | None = None,
    ) -> dict[tuple[int, str], dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]]:
        """Load reference angles into a nested dict.

        Returns:
            `{(subject, sequence): {(joint, dof): (frames, values_deg)}}`.
            Frames are sorted ascending; values are float64.
        """
        trials = self.trials(cohort=cohort, subject_filter=subject_filter)
        if trials.empty:
            return {}
        wanted_keys = set(zip(trials["subject_id"], trials["sequence_id"]))

        gt = pq.read_table(
            self.root / "gt_angles.parquet",
            filters=[("subject_id", "in", trials["subject_id"].unique().tolist())],
        ).to_pandas()

        gt["trial_key"] = list(zip(gt["subject_id"], gt["sequence_id"]))
        gt = gt[gt["trial_key"].isin(wanted_keys)]

        out: dict[tuple[int, str], dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]] = {}
        for (sub, seq, joint, dof), grp in gt.groupby(
            ["subject_id", "sequence_id", "joint", "dof"], sort=False
        ):
            grp = grp.sort_values("frame_idx")
            key = (int(sub), seq)
            out.setdefault(key, {})[(joint, dof)] = (
                grp["frame_idx"].to_numpy(),
                grp["value_deg"].to_numpy(dtype=float),
            )
        return out
