"""Phases 1 and 2 and the offsets, read from the SOMA -> lab model table instead of searched for.

DIAL decodes `R_motion = R_local · R_rest_local⁻¹`, `R_local = R_parentᵀ R_child`
(SOMA world rotations). The table (`dial.reference.table`) says the lab
model's joint is

    R_joint = (R_parent turn_p)ᵀ (R_child turn_c) = (turn_pᵀ R_motion turn_p) · J0,
    J0 = turn_pᵀ R_rest_local turn_c,

so the motion is the lab chain's own turns, R(a1, q1) R(a2, q2) R(a3, q3),
about its axes carried into the SOMA parent's frame (`turn_p @ a`). It is read
back by the Cardan decode in that same order (`decompose_custom_axes` solves
R = R(e3) R(e2) R(e1), so e3 = a1, e2 = a2, e1 = a3): exactly the coordinates
the lab model would give for the same rotation, at any range, which swing-twist
is not (hip rotation drifts 6 degrees on average over squat-sized poses). A chain
with fewer than three axes (ankle, elbow) is completed with axes square to it,
whose turns stay informational. Those are the axes (Phase 2) and each lab
coordinate's component and sign (Phase 1); the offset is J0 read through the
chain, the lab angles of the body's own rest. The pelvis moves about the
world's axes, its rest heading removed. Measured from the lab model's neutral
(`lab_neutral_rest`, what `dial from-soma` writes as the rest) J0 is the
identity and every offset is 0. Only Phase 3's weights are left to fit, and
they carry only the body model's own error.
"""
from __future__ import annotations

import numpy as np

from dial.reference.angles import chain_coordinates
from dial.reference.table import FORWARD, UP, soma_isb_table
from dial.validation.bundle import joint_base

# The decode the table's axes are for, and the dof each Cardan component carries (the payload's `perm`): component
# 2 is the chain's first turn (flexion), 1 its second (adduction), 0 its third (rotation).
DECOMPOSITION = "cardan"
PERM = ("rotation", "adduction", "flexion")
ORDER = "yxz"


def _pick(chain: list[dict], coordinate: str) -> tuple[int, int]:
    """(component, sign) a lab coordinate is read from: its own turn in the chain (the step that moves it one for
    one, not a coupled one), signed by that step's slope; the axis's direction is carried in the axis itself."""
    steps = [position for position, step in enumerate(chain) if step["coordinate"] == coordinate]
    position = next((at for at in steps if abs(abs(chain[at]["polynomial"][-2]) - 1.0) < 1e-9), steps[0])
    return 2 - position, int(np.sign(chain[position]["polynomial"][-2]))


def _axes(chain: list[dict], frame: np.ndarray) -> list[list[float]]:
    """(e1, e2, e3) for `decompose_custom_axes`: the chain's turns last to first, each axis carried into the SOMA
    frame by `frame` (its columns the ISB axes). A one-turn chain (the elbow) is completed innermost by the bone's own
    long axis (ISB Y) and a middle axis square to both, so a twist the body model's segment carries and the lab
    model's does not (SOMA's forearm holds the forearm's turn, about 100 degrees in an everyday arm; the lab puts it
    on the radius) is read off on its own turn and leaves the elbow exact. A two-turn chain (the ankle and subtalar)
    is completed square to both its turns: its subtalar axis already leans far toward the shin's long axis, and the
    long axis beside it would make a near-repeated axis that GEM-X's noise swings between (measured held out: ankle
    flexion MAE 13/25 deg against 7/14)."""
    turns = [frame @ (np.asarray(step["axis"], float) / np.linalg.norm(step["axis"])) for step in chain]
    if len(turns) == 1:
        long_axis = frame[:, 1] / np.linalg.norm(frame[:, 1])
        middle = np.cross(long_axis, turns[0])
        turns += [middle / np.linalg.norm(middle), long_axis]
    elif len(turns) == 2:
        across = np.cross(turns[1], turns[0])
        turns.append(across / np.linalg.norm(across))
    return [turn.tolist() for turn in reversed(turns)]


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
    add("pelvis", pelvis["chain"], pelvis["dofs"], _axes(pelvis["chain"], lab), unturn.T @ pelvis_rest)

    for joint, row in table["joints"].items():
        parent_turn, child_turn = np.asarray(row["parent_turn"], float), np.asarray(row["child_turn"], float)
        rest_local = rest[index[row["parent"]]].T @ rest[index[row["child"]]]
        add(joint, row["chain"], row["dofs"], _axes(row["chain"], parent_turn), parent_turn.T @ rest_local @ child_turn)

    offset_by_base_dof = {key: float(np.mean(values)) for key, values in offsets.items()}
    return axes_per_side, picks, offset_by_base_dof
