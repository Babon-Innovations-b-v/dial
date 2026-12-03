"""The fixed lookup table from SOMA segment rotations to the lab model's joint coordinates.

SOMA is one rig (its joint frames at bind are the same on every body) and the
lab reference is one OpenSim model (LaiUhlrich2022, the OpenCap LabValidation
model), so the conversion is one table, determined once (`dial isb-table` on
SOMA's template body and the model's `.osim`) and shipped as
`soma_isb_joints.json`. Each row names, for one joint, the SOMA parent and
child joints, the fixed turn that takes each joint's frame to its ISB
anatomical frame (which stands for the model's body frame: both are X
anterior, Y up, Z to the right in the standing pose), and the model's own
rotation chain for that joint, copied from the `.osim`:

    R_joint = (R_parent_world @ parent_turn).T @ (R_child_world @ child_turn)
    R_joint = Rot(axis_1, p_1(q)) @ Rot(axis_2, p_2(q)) @ ...   (body-fixed, in order)

`axis_i` is in the parent's body frame, `p_i` a polynomial (highest power
first, radians) of one coordinate `q`. The coordinates that make the chain
equal R_joint are the angles, in the model's own sequence, signs and
couplings: Z-X-Y for the pelvis, lumbar, hips and shoulders, the knee's
coupled rotation, the ankle and subtalar hinges, the elbow hinge. The pelvis
has no parent: it is read against a ground frame turned to the direction of
travel.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from importlib import resources
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dial.reference.frames import SEGMENTS

TABLE_FILE = "soma_isb_joints.json"
# SOMA's world: Y up, Z the way the body faces at rest; the lab frame's columns are forward, up, right.
UP, FORWARD = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
LAB = np.column_stack([FORWARD, UP, np.cross(FORWARD, UP)])

# DIAL joint -> (parent ISB frame, child ISB frame, the lab model's joints in order, {dof: model coordinate}).
LAB_JOINTS = {
    "trunk": ("pelvis", "thorax", ("back",),
              {"flexion": "lumbar_extension", "adduction": "lumbar_bending", "rotation": "lumbar_rotation"}),
    **{f"hip_{side.upper()}": ("pelvis", f"femur_{side}", (f"hip_{side}",),
                               {"flexion": f"hip_flexion_{side}", "adduction": f"hip_adduction_{side}",
                                "rotation": f"hip_rotation_{side}"}) for side in "rl"},
    **{f"knee_{side.upper()}": (f"femur_{side}", f"tibia_{side}", (f"walker_knee_{side}",),
                                {"flexion": f"knee_angle_{side}"}) for side in "rl"},
    **{f"ankle_{side.upper()}": (f"tibia_{side}", f"foot_{side}", (f"ankle_{side}", f"subtalar_{side}"),
                                 {"flexion": f"ankle_angle_{side}", "adduction": f"subtalar_angle_{side}"})
       for side in "rl"},
    **{f"shoulder_{side.upper()}": ("thorax", f"humerus_{side}", (f"acromial_{side}",),
                                    {"flexion": f"arm_flex_{side}", "adduction": f"arm_add_{side}",
                                     "rotation": f"arm_rot_{side}"}) for side in "rl"},
    **{f"elbow_{side.upper()}": (f"humerus_{side}", f"forearm_{side}", (f"elbow_{side}",),
                                 {"flexion": f"elbow_flex_{side}"}) for side in "rl"},
}
LAB_PELVIS = ("ground_pelvis", {"flexion": "pelvis_tilt", "adduction": "pelvis_list", "rotation": "pelvis_rotation"})


def _rounded(matrix) -> list:
    return np.round(np.asarray(matrix, float), 9).tolist()


def _offset(joint: ET.Element) -> np.ndarray:
    """The joint's frame in its parent body (OpenSim orientations are body-fixed X-Y-Z)."""
    parent_name, child_name = joint.findtext("socket_parent_frame"), joint.findtext("socket_child_frame")
    orientations = {frame.get("name"): np.array(frame.findtext("orientation").split(), float)
                    for frame in joint.iter("PhysicalOffsetFrame")}
    parent, child = orientations[parent_name], orientations[child_name]
    if not np.allclose(parent, child):
        raise ValueError(f"{joint.get('name')}: parent and child offset frames differ, the zero pose is not "
                         "the identity")
    return Rotation.from_euler("XYZ", parent).as_matrix()


def _polynomial(function: ET.Element) -> list[float] | None:
    """A rotation function as polynomial coefficients, highest power first (None: a zero constant)."""
    if function.tag == "Constant":
        if float(function.findtext("value")) != 0.0:
            raise ValueError("a rotation fixed at a non-zero constant")
        return None
    if function.tag in ("LinearFunction", "PolynomialFunction"):
        return [float(value) for value in function.findtext("coefficients").split()]
    raise ValueError(f"unsupported rotation function {function.tag}")


def _steps(joint: ET.Element) -> list[dict]:
    """One joint's rotations as chain steps, axes in its parent body's frame."""
    offset = _offset(joint)
    if joint.tag == "PinJoint":
        coordinate = joint.find("coordinates/Coordinate").get("name")
        return [{"axis": _rounded(offset[:, 2]), "coordinate": coordinate, "polynomial": [1.0, 0.0]}]
    if joint.tag != "CustomJoint":
        raise ValueError(f"unsupported joint type {joint.tag}")
    steps = []
    for axis in joint.find("SpatialTransform"):
        if not axis.get("name", "").startswith("rotation"):
            continue
        functions = [child for child in axis if child.tag not in ("coordinates", "axis")]
        polynomial = _polynomial(functions[0])
        if polynomial is None:
            continue
        direction = np.array(axis.findtext("axis").split(), float)
        steps.append({"axis": _rounded(offset @ (direction / np.linalg.norm(direction))),
                      "coordinate": axis.findtext("coordinates").strip(), "polynomial": polynomial})
    return steps


def lab_model(osim_path: Path) -> dict:
    """The lab model's rotation chain for every DIAL joint, read from its `.osim`."""
    joints = {joint.get("name"): joint for joint in ET.parse(osim_path).getroot().iter()
              if joint.tag in ("CustomJoint", "PinJoint")}
    chain = lambda names: [step for name in names for step in _steps(joints[name])]  # noqa: E731
    pelvis_joint, pelvis_dofs = LAB_PELVIS
    return {"pelvis": {"segment": SEGMENTS["pelvis"], "chain": chain((pelvis_joint,)), "dofs": pelvis_dofs},
            "joints": {joint: {"parent": SEGMENTS[parent], "child": SEGMENTS[child],
                               "chain": chain(lab_joints), "dofs": dofs}
                       for joint, (parent, child, lab_joints, dofs) in LAB_JOINTS.items()}}


def table_from_turns(turns: dict[str, np.ndarray], model: dict, source: str = "") -> dict:
    """The lookup table: the lab model's chains (`lab_model`) with SOMA's turns ({ISB frame: 3 x 3}) added."""
    frame_of = {segment: frame for frame, segment in SEGMENTS.items()}
    joints = {joint: {"parent": row["parent"], "child": row["child"],
                      "parent_turn": _rounded(turns[frame_of[row["parent"]]]),
                      "child_turn": _rounded(turns[frame_of[row["child"]]]),
                      "chain": row["chain"], "dofs": row["dofs"]}
              for joint, row in model["joints"].items()}
    pelvis = model["pelvis"]
    return {"source": source,
            "rule": "R_joint = (R_parent @ parent_turn).T @ (R_child @ child_turn) = product of "
                    "Rot(axis, polyval(polynomial, q)) over the chain in order (body-fixed, radians); "
                    "each dof is the coordinate q that solves it, in degrees",
            "pelvis": {"segment": pelvis["segment"], "turn": _rounded(turns[frame_of[pelvis["segment"]]]),
                       "chain": pelvis["chain"], "dofs": pelvis["dofs"],
                       "ground": "the world's vertical, turned about it to the direction of travel"},
            "joints": joints}


def lab_neutral_rest(names: list[str], rest: np.ndarray, table: dict | None = None) -> np.ndarray:
    """`rest` (joints x 3 x 3, world) with every table segment turned to the lab model's neutral.

    The neutral is the pose at which every coordinate of the lab model is zero: each ISB frame on the world's
    axes (forward, up, right), so `R_segment = LAB @ turnᵀ`. SOMA's joint frames are the same on every body, so
    this rest is too; a motion measured from it reads each lab coordinate with no offset. Segments outside the
    table keep their given rest.
    """
    table = table or soma_isb_table()
    index = {str(name): position for position, name in enumerate(names)}
    neutral = np.array(rest, dtype=float, copy=True)
    neutral[index[table["pelvis"]["segment"]]] = LAB @ np.asarray(table["pelvis"]["turn"], float).T
    for row in table["joints"].values():
        for side in ("parent", "child"):
            neutral[index[row[side]]] = LAB @ np.asarray(row[f"{side}_turn"], float).T
    return neutral


def soma_isb_table() -> dict:
    """The shipped SOMA -> lab model table."""
    return json.loads(resources.files("dial.reference").joinpath(TABLE_FILE).read_text())
