"""A SOMA body from GEM-X (SCORE's `tools/labval/on_gemx.py` soma.npz) -> the per-trial .npz `build-bundle` reads.

soma.npz holds `names` (SOMA's 78 public joints, its virtual Root first), `world` (frames x 78 x 4 x 4, GEM-X's world
frame, y up) and `start` (the clip's start in the video, s) at GEM-X's 30 Hz. The trial file takes every joint's world
rotation as `global_rots` and, as `rest_global_rots`, the rest production subtracts: SOMA posed with every rotation
zero (`soma_zero_pose_rest.json`), so a table fitted here reads the same matrices as production's GEM-X runs.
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
    if names != rest_names:
        raise ValueError(f"{soma_path}: its joints are not SOMA's 78 public joints in the rest table's order")
    times = start + np.arange(len(world)) / GEMX_FPS
    frame_idx = np.rint(times * rate).astype(int)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, frame_idx=frame_idx, joint_names=np.array(names), global_rots=world[..., :3, :3],
                        rest_global_rots=rest)
    return out_path
