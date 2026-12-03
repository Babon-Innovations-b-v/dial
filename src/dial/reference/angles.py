"""Reference ISB joint angles from SOMA segment rotations, in DIAL's ground-truth schema.

Every joint is the ISB joint coordinate system, Z (flexion) - X (adduction) -
Y (rotation) of the child frame against the parent frame, the sequence and
axes of OpenSim's lower-limb, lumbar and arm coordinates, so the values sit in
the same convention as the OpenCap LabValidation reference. Left-side
adduction and rotation are mirrored so that adduction, internal rotation and
inversion read positive on both sides; knee flexion turns about -Z. As in the lab reference DIAL is
fitted to (OpenSim's raw coordinates, no sign changed), trunk "flexion" is OpenSim's lumbar_extension and
reads positive leaning back, and pelvis "flexion" is pelvis_tilt and reads negative tipping forward.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


# Hips' horizontal speed below which the direction of travel, and with it pelvis rotation, is undefined (m/s).
MIN_TRAVEL_SPEED = 0.2
# Half-width of the window over which the direction of travel is read (s).
TRAVEL_WINDOW_S = 0.1

# joint -> (parent frame, child frame, {dof: (ZXY component, sign)})
JOINTS = {
    "trunk": ("pelvis", "thorax", {"flexion": (0, +1), "adduction": (1, +1), "rotation": (2, +1)}),
    **{f"hip_{side.upper()}": ("pelvis", f"femur_{side}",
                               {"flexion": (0, +1), "adduction": (1, mirror), "rotation": (2, mirror)})
       for side, mirror in (("r", +1), ("l", -1))},
    **{f"knee_{side.upper()}": (f"femur_{side}", f"tibia_{side}", {"flexion": (0, -1)}) for side in "rl"},
    **{f"ankle_{side.upper()}": (f"tibia_{side}", f"foot_{side}",
                                 {"flexion": (0, +1), "adduction": (1, mirror)})
       for side, mirror in (("r", +1), ("l", -1))},
    **{f"shoulder_{side.upper()}": ("thorax", f"humerus_{side}",
                                    {"flexion": (0, +1), "adduction": (1, mirror), "rotation": (2, mirror)})
       for side, mirror in (("r", +1), ("l", -1))},
    **{f"elbow_{side.upper()}": (f"humerus_{side}", f"forearm_{side}", {"flexion": (0, +1)}) for side in "rl"},
}


def _zxy_degrees(parent: np.ndarray, child: np.ndarray) -> np.ndarray:
    """Intrinsic Z-X-Y angles of the child against the parent (frames x 3, degrees)."""
    relative = np.swapaxes(parent, -1, -2) @ child
    return Rotation.from_matrix(relative).as_euler("ZXY", degrees=True)


def _wrapped(degrees: np.ndarray) -> np.ndarray:
    return (degrees + 180.0) % 360.0 - 180.0


def pelvis_angles(pelvis: np.ndarray, hips: np.ndarray, rate: float, up: np.ndarray, forward: np.ndarray
                  ) -> dict[str, np.ndarray]:
    """Pelvis tilt and obliquity with the heading removed, and rotation against the direction of travel.

    `pelvis`: frames x 3 x 3 ISB frame; `hips`: frames x 3 position of the Hips joint; `up`, `forward`: the
    world's up and any horizontal axis (the heading's zero).
    """
    lab = np.column_stack([forward, up, np.cross(forward, up)])
    heading, tilt, obliquity = Rotation.from_matrix(lab.T @ pelvis).as_euler("YZX", degrees=True).T
    step = max(1, int(round(TRAVEL_WINDOW_S * rate)))
    padded = np.pad(hips, ((step, step), (0, 0)), mode="edge")
    velocity = (padded[2 * step:] - padded[:-2 * step]) * rate / (2 * step)
    along, across = velocity @ lab[:, 0], velocity @ lab[:, 2]
    speed = np.hypot(along, across)
    travel = np.degrees(np.arctan2(-across, along))
    rotation = np.where(speed >= MIN_TRAVEL_SPEED, _wrapped(heading - travel), np.nan)
    return {"flexion": tilt, "adduction": obliquity, "rotation": rotation}


def reference_angles(segments: list[str], worlds: np.ndarray, rate: float, table: dict | None = None,
                     up=(0.0, 1.0, 0.0), forward=(0.0, 0.0, 1.0)) -> dict[str, dict[str, np.ndarray]]:
    """Every joint's reference angles (joint -> dof -> frames, degrees) of one SOMA body's clip.

    `segments`: the segment names in `worlds`' order; `worlds`: frames x segments x 4 x 4 (world, metres);
    `table`: the SOMA -> ISB lookup table (default: the shipped one, `dial.reference.table`).
    """
    if table is None:
        from dial.reference.table import soma_isb_table
        table = soma_isb_table()
    index = {str(name): position for position, name in enumerate(segments)}
    rotations = np.asarray(worlds, float)[..., :3, :3]

    def isb_frame(segment, turn):
        return rotations[:, index[segment]] @ np.asarray(turn, float)

    pelvis = table["pelvis"]
    hips = np.asarray(worlds, float)[:, index[pelvis["segment"]], :3, 3]
    found = {"pelvis": pelvis_angles(isb_frame(pelvis["segment"], pelvis["turn"]), hips, rate,
                                     np.asarray(up, float), np.asarray(forward, float))}
    for joint, row in table["joints"].items():
        angles = _zxy_degrees(isb_frame(row["parent"], row["parent_turn"]), isb_frame(row["child"], row["child_turn"]))
        found[joint] = {dof: sign * angles[:, component] for dof, (component, sign) in row["dofs"].items()}
    return found


def as_gt_rows(angles: dict[str, dict[str, np.ndarray]], subject_id: int, sequence_id: str) -> pd.DataFrame:
    """The angles as DIAL's canonical ground-truth CSV rows (docs/calibrate.md), NaN frames left out."""
    parts = []
    for joint, dofs in angles.items():
        for dof, values in dofs.items():
            keep = np.isfinite(values)
            parts.append(pd.DataFrame({
                "subject_id": subject_id, "sequence_id": sequence_id,
                "frame_idx": np.flatnonzero(keep), "joint": joint, "dof": dof, "value_deg": values[keep]}))
    return pd.concat(parts, ignore_index=True)
