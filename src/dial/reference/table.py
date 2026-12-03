"""The fixed lookup table from SOMA segment rotations to ISB / OpenSim joint angles.

SOMA is one rig (its joint frames at bind are the same on every body) and ISB
is one convention, so the conversion is one table, determined once
(`dial isb-table` on SOMA's template body) and shipped as
`soma_isb_joints.json`. Each row names, for one joint, the SOMA parent and
child joints, the fixed turn that takes each joint's frame to its ISB
anatomical frame, and which component of the Z-X-Y angles of child against
parent gives which clinical angle, with its sign:

    R_joint = (R_parent_world @ parent_turn).T @ (R_child_world @ child_turn)
    angle   = sign * ZXY(R_joint)[component]

The pelvis has no parent: its frame (Hips @ turn) is read against the world's
vertical, and its rotation against the direction of travel.
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from dial.reference.angles import JOINTS
from dial.reference.frames import SEGMENTS

TABLE_FILE = "soma_isb_joints.json"


def _rounded(matrix: np.ndarray) -> list:
    return np.round(np.asarray(matrix, float), 9).tolist()


def table_from_turns(turns: dict[str, np.ndarray], source: str = "") -> dict:
    """The lookup table for per-frame turns ({ISB frame name: 3 x 3, the turn from its SOMA joint's frame})."""
    joints = {joint: {"parent": SEGMENTS[parent], "child": SEGMENTS[child],
                      "parent_turn": _rounded(turns[parent]), "child_turn": _rounded(turns[child]),
                      "dofs": {dof: [component, sign] for dof, (component, sign) in dofs.items()}}
              for joint, (parent, child, dofs) in JOINTS.items()}
    return {"source": source,
            "rule": "R_joint = (R_parent @ parent_turn).T @ (R_child @ child_turn); angle = sign * "
                    "intrinsic ZXY(R_joint)[component], degrees",
            "pelvis": {"segment": SEGMENTS["pelvis"], "turn": _rounded(turns["pelvis"]),
                       "dofs": "flexion = pelvis_tilt, adduction = pelvis_list against the world's vertical; "
                               "rotation against the direction of travel"},
            "joints": joints}


def soma_isb_table() -> dict:
    """The shipped SOMA -> ISB table."""
    return json.loads(resources.files("dial.reference").joinpath(TABLE_FILE).read_text())
