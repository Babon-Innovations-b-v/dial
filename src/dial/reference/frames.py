"""ISB anatomical frames on a SOMA body, read once at its bind.

Each frame follows the ISB recommendations (Wu et al. 2002 for the pelvis,
hip, knee and ankle; Wu et al. 2005 for the thorax, shoulder and elbow): X
anterior, Y superior (along the segment, proximal), Z to the subject's
right, built from bony landmarks on SOMA's skin and from SOMA's joint
centres. A segment's frame is fixed to the segment, so it is read once at
the bind and carried by the segment's rotation every frame afterwards
(`turns`): never fitted, and independent of whatever rest pose a rig uses.
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

# The SOMA rig joints that stand at a segment's joint centre.
HIP = {"r": "RightLeg", "l": "LeftLeg"}
KNEE = {"r": "RightShin", "l": "LeftShin"}
SHOULDER = {"r": "RightArm", "l": "LeftArm"}
ELBOW = {"r": "RightForeArm", "l": "LeftForeArm"}
# The SOMA segment each ISB frame rides on.
SEGMENTS = {
    "pelvis": "Hips", "thorax": "Chest",
    "femur_r": "RightLeg", "femur_l": "LeftLeg",
    "tibia_r": "RightShin", "tibia_l": "LeftShin",
    "foot_r": "RightFoot", "foot_l": "LeftFoot",
    "humerus_r": "RightArm", "humerus_l": "LeftArm",
    "forearm_r": "RightForeArm", "forearm_l": "LeftForeArm",
}


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-9:
        raise ValueError("degenerate landmark geometry: a frame axis has zero length")
    return vector / norm


def _frame_from_y(long_axis: np.ndarray, right_hint: np.ndarray) -> np.ndarray:
    """Y along `long_axis`, Z the part of `right_hint` square to it, X = Y x Z (columns X, Y, Z)."""
    y_axis = _unit(long_axis)
    z_axis = _unit(right_hint - (right_hint @ y_axis) * y_axis)
    return np.column_stack([np.cross(y_axis, z_axis), y_axis, z_axis])


def _side_line(lateral: np.ndarray, medial: np.ndarray, side: str) -> np.ndarray:
    """A medio-lateral landmark line turned to point to the subject's right."""
    return lateral - medial if side == "r" else medial - lateral


def landmark_rows() -> dict:
    """The landmark rows shipped with DIAL: name -> {"face", "barycentric"}."""
    text = resources.files("dial.reference").joinpath("soma_landmarks.json").read_text()
    return json.loads(text)["landmarks"]


def landmarks_on_mesh(points: np.ndarray, faces: np.ndarray) -> dict[str, np.ndarray]:
    """Each shipped landmark on a mesh of SOMA's LOD-low topology (name -> xyz)."""
    points, faces = np.asarray(points, float), np.asarray(faces)
    return {name: np.asarray(row["barycentric"]) @ points[faces[row["face"]]]
            for name, row in landmark_rows().items()}


def isb_frames(joint_centres: dict[str, np.ndarray], marks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Every ISB frame (3 x 3, columns X, Y, Z, world) from joint centres (rig joint name -> xyz) and landmarks."""
    mid = lambda *names: np.mean([marks[name] for name in names], axis=0)  # noqa: E731
    right = marks["ASIS_r"] - marks["ASIS_l"]
    frames: dict[str, np.ndarray] = {}

    z_axis = _unit(right)
    forward = mid("ASIS_r", "ASIS_l") - mid("PSIS_r", "PSIS_l")
    x_axis = _unit(forward - (forward @ z_axis) * z_axis)
    frames["pelvis"] = np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis])

    upper, lower = mid("jugular_notch", "spinous_C7"), mid("xiphoid", "spinous_T8")
    normal = np.cross(marks["spinous_C7"] - marks["jugular_notch"], lower - marks["jugular_notch"])
    frames["thorax"] = _frame_from_y(upper - lower, normal if normal @ right > 0 else -normal)

    for side in "rl":
        frames[f"femur_{side}"] = _frame_from_y(
            joint_centres[HIP[side]] - mid(f"femur_lateral_epicondyle_{side}", f"femur_medial_epicondyle_{side}"),
            _side_line(marks[f"femur_lateral_epicondyle_{side}"], marks[f"femur_medial_epicondyle_{side}"], side))
        frames[f"tibia_{side}"] = _frame_from_y(
            joint_centres[KNEE[side]] - mid(f"lateral_malleolus_{side}", f"medial_malleolus_{side}"),
            _side_line(marks[f"lateral_malleolus_{side}"], marks[f"medial_malleolus_{side}"], side))
        # Wu et al. 2002: the calcaneus frame coincides with the tibia's in the neutral (standing) pose.
        frames[f"foot_{side}"] = frames[f"tibia_{side}"]
        frames[f"humerus_{side}"] = _frame_from_y(
            joint_centres[SHOULDER[side]]
            - mid(f"humerus_lateral_epicondyle_{side}", f"humerus_medial_epicondyle_{side}"),
            _side_line(marks[f"humerus_lateral_epicondyle_{side}"], marks[f"humerus_medial_epicondyle_{side}"], side))
        # The radius is lateral in the anatomical position, so the styloid line points the frame's Z.
        frames[f"forearm_{side}"] = _frame_from_y(
            mid(f"humerus_lateral_epicondyle_{side}", f"humerus_medial_epicondyle_{side}")
            - marks[f"ulnar_styloid_{side}"],
            _side_line(marks[f"radial_styloid_{side}"], marks[f"ulnar_styloid_{side}"], side))
    return frames


def turns(names: list[str], bind: np.ndarray, points: np.ndarray, faces: np.ndarray) -> dict[str, np.ndarray]:
    """Each ISB frame as a fixed turn on its SOMA segment (frame -> 3 x 3): ISB_world = R_segment_world @ turn.

    `names`, `bind` (joints x 4 x 4, world): the rig; `points`, `faces`: the body's mesh at that bind.
    """
    bind = np.asarray(bind, float)
    index = {str(name): position for position, name in enumerate(names)}
    centres = {name: bind[position, :3, 3] for name, position in index.items()}
    found = isb_frames(centres, landmarks_on_mesh(points, faces))
    return {frame: bind[index[SEGMENTS[frame]], :3, :3].T @ world for frame, world in found.items()}
