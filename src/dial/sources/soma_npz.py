"""A SOMA body from GEM-X (SCORE's `tools/labval/on_gemx.py` soma.npz) -> the per-trial .npz `build-bundle` reads.

soma.npz holds `names` (SOMA's 78 public joints, its virtual Root first), `world` (frames x 78 x 4 x 4, GEM-X's world
frame, y up), `start` (the clip's start in the video, s) at GEM-X's 30 Hz, and `rest` (78 x 4 x 4: this person posed with
every rotation and the translation zero). The trial file takes every joint's world rotation as `global_rots`
and, as `rest_global_rots`, the lab model's neutral (`dial.reference.lab_neutral_rest`: every coordinate of
LaiUhlrich2022 zero) for every segment the SOMA -> lab table covers, so each joint's motion is measured from the
same zero as the lab model, SCORE's MyoFullBody and the reference, and reads with no offset. The segments outside
the table (hands, head) keep the recording's own rest, or SOMA's template zero pose (`soma_zero_pose_rest.json`)
when an older soma.npz carries none.
"""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import numpy as np

GEMX_FPS = 30.0  # GEM-X Motion normalises every clip to 30 Hz


def zero_pose_rest() -> tuple[list[str], np.ndarray]:
    """SOMA's zero-pose rest: (joint names, joints x 3 x 3)."""
    data = json.loads(resources.files("dial.sources").joinpath("soma_zero_pose_rest.json").read_text())
    return data["joint_names"], np.asarray(data["rest_global_rots"], float)


def trial_from_soma(soma_path: str | Path, out_path: str | Path, rate: float = GEMX_FPS) -> Path:
    """Write the trial .npz for one GEM-X SOMA body; `rate` is the reference's frame rate (frames are matched by time)."""
    rest_names, rest = zero_pose_rest()
    with np.load(soma_path, allow_pickle=False) as soma:
        names = [str(name) for name in soma["names"]]
        world = np.asarray(soma["world"], float)
        start = float(soma["start"]) if "start" in soma.files else 0.0
        own_rest = np.asarray(soma["rest"], float)[:, :3, :3] if "rest" in soma.files else None
    if names != rest_names:
        raise ValueError(f"{soma_path}: its joints are not SOMA's 78 public joints in the rest table's order")
    if own_rest is not None:
        rest = own_rest
    from dial.reference.table import lab_neutral_rest
    rest = lab_neutral_rest(names, rest)
    times = start + np.arange(len(world)) / GEMX_FPS
    frame_idx, rotations = _on_reference_frames(times, world[..., :3, :3], rate)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, frame_idx=frame_idx, joint_names=np.array(names), global_rots=rotations,
                        rest_global_rots=rest)
    return out_path


def _on_reference_frames(times: np.ndarray, rotations: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """GEM-X's 30 Hz rotations (frames x joints x 3 x 3) on the reference's frames: every frame between the first and
    the last video frame, each joint slerped between its two neighbouring video frames. Validation filters a trial at
    the reference's rate, so a prediction left at one sample in three would be smoothed three times too hard. A rate
    at or below GEM-X's keeps the video frames, matched by time."""
    if rate <= GEMX_FPS or len(times) < 2:
        return np.rint(times * rate).astype(int), rotations
    from scipy.spatial.transform import Rotation, Slerp
    frame_idx = np.arange(int(np.ceil(times[0] * rate - 1e-9)), int(np.floor(times[-1] * rate + 1e-9)) + 1)
    at = np.clip(frame_idx / rate, times[0], times[-1])
    out = np.empty((len(frame_idx), rotations.shape[1], 3, 3))
    for joint in range(rotations.shape[1]):
        out[:, joint] = Slerp(times, Rotation.from_matrix(rotations[:, joint]))(at).as_matrix()
    return frame_idx, out
