"""Phases 1 and 2 and the offsets, read from the SOMA -> lab model table instead of searched for.

DIAL decodes `R_motion = R_local · R_rest_local⁻¹`, `R_local = R_parentᵀ R_child`
(SOMA world rotations). The table (`dial.reference.table`) says the lab
model's joint is

    R_joint = (R_parent turn_p)ᵀ (R_child turn_c) = (turn_pᵀ R_motion turn_p) · J0,
    J0 = turn_pᵀ R_rest_local turn_c,

so the motion is a rotation about the parent's ISB axes, which in the SOMA
parent's frame are the columns of `turn_p`: Y (the bone, twisted about), Z
(flexion), X (adduction). Those are the axes (Phase 2), each lab coordinate
reads the component of the axis its chain turns about, with the chain's sign
(Phase 1), and the offset is J0 read through the chain: the lab angles of the
body's own rest. The pelvis moves about the world's axes, its rest heading
removed. Only Phase 3's weights are left to fit, and they carry only the body
model's own error.
"""
from __future__ import annotations

import numpy as np

from dial.reference.angles import chain_coordinates
from dial.reference.table import soma_isb_table
from dial.validation.bundle import joint_base

# Swing-twist component of each ISB axis: 0 the twist about Y, 1 the swing about Z, 2 the swing about X.
_COMPONENT = {0: 2, 1: 0, 2: 1}
# The dof each component carries, in component order (the payload's `perm`), and the order string it implies.
PERM = ("rotation", "flexion", "adduction")
ORDER = "yzx"
# The world's up and forward, as the reference reads the pelvis (`dial.reference.angles.reference_angles`).
UP, FORWARD = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])


def _pick(chain: list[dict], coordinate: str) -> tuple[int, int]:
    """(component, sign) of the swing-twist channel a lab coordinate is read from."""
    step = next(step for step in chain if step["coordinate"] == coordinate)
    axis = np.asarray(step["axis"], float)
    index = int(np.argmax(np.abs(axis)))
    return _COMPONENT[index], int(np.sign(axis[index]) * np.sign(step["polynomial"][-2]))


def _axes(isb_columns: np.ndarray) -> list[list[float]]:
    """(e1, e2, e3) = the ISB Y, Z and X axes."""
    return [isb_columns[:, 1].tolist(), isb_columns[:, 2].tolist(), isb_columns[:, 0].tolist()]


def fixed_calibration(rest_names: list[str], rest: np.ndarray, table: dict | None = None
                      ) -> tuple[dict, dict, dict]:
    """(axes_per_side, picks_per_base, offset_by_base_dof) in `calibrate`'s precomputed form.

    `rest_names`, `rest` (joints x 3 x 3): the body's own rest world rotations, the ones its `R_motion` removes.
    """
    table = table or soma_isb_table()
    index = {str(name): position for position, name in enumerate(rest_names)}
    rest = np.asarray(rest, float)
    axes_per_side: dict[str, list[list[float]]] = {}
    picks: dict[str, tuple] = {}
    offsets: dict[tuple[str, str], list[float]] = {}

    def add(joint, chain, dofs, axes, rest_relative):
        axes_per_side[joint] = axes
        at_rest = chain_coordinates(chain, rest_relative[None])
        base = joint_base(joint)
        _, _, base_picks = picks.setdefault(base, (ORDER, PERM, {}))
        for dof, coordinate in dofs.items():
            component, sign = _pick(chain, coordinate)
            if PERM[component] != dof:
                raise ValueError(f"{joint}/{dof}: the lab chain reads it from component {component} "
                                 f"({PERM[component]}), not its own")
            base_picks[(joint, dof)] = {"idx": component, "sign": sign, "mean_r": None, "mean_bias": None}
            offsets.setdefault((base, dof), []).append(float(at_rest[coordinate][0]))

    pelvis = table["pelvis"]
    lab = np.column_stack([FORWARD, UP, np.cross(FORWARD, UP)])
    pelvis_rest = lab.T @ rest[index[pelvis["segment"]]] @ np.asarray(pelvis["turn"], float)
    heading = np.arctan2(-pelvis_rest[2, 0], pelvis_rest[0, 0])
    unturn = np.array([[np.cos(heading), 0.0, np.sin(heading)], [0.0, 1.0, 0.0],
                       [-np.sin(heading), 0.0, np.cos(heading)]])
    add("pelvis", pelvis["chain"], pelvis["dofs"], _axes(lab), unturn.T @ pelvis_rest)

    for joint, row in table["joints"].items():
        parent_turn, child_turn = np.asarray(row["parent_turn"], float), np.asarray(row["child_turn"], float)
        rest_local = rest[index[row["parent"]]].T @ rest[index[row["child"]]]
        add(joint, row["chain"], row["dofs"], _axes(parent_turn), parent_turn.T @ rest_local @ child_turn)

    offset_by_base_dof = {key: float(np.mean(values)) for key, values in offsets.items()}
    return axes_per_side, picks, offset_by_base_dof
