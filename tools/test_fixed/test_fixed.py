"""The table-read calibration reads back the lab coordinates a body was posed at, with no offset and no fit.

Synthetic ground truth: SOMA's template rest with every table segment turned to
the lab model's neutral (each ISB frame on the world's axes), then each frame
posed at known random lab coordinates, every joint at once, through the lab
model's own chains: the pelvis in the lab, each child on its parent. The
extraction's own step 1 turns the pose into each joint's motion from that
neutral; `fixed_calibration`'s axes, component and sign, with its offsets (all
0) and weight 1, must give each coordinate back, the RMSE within the bound the
swing-twist reading leaves at that range of motion (the curvature Phase 3's
weights take up).

Run: `pytest tools/test_fixed/test_fixed.py`
"""
import numpy as np
import pytest

from dial.calibrate.fixed import fixed_calibration
from dial.kinematics.decompose import decompose_swing_twist
from dial.kinematics.extract import _motion_matrices_per_joint
from dial.reference import lab_neutral_rest, soma_isb_table
from dial.reference.angles import _chain
from dial.reference.frames import SEGMENTS
from dial.sources.soma_npz import zero_pose_rest

FRAMES = 200
LAB = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # forward, up, right in SOMA's world


@pytest.mark.parametrize("size, bound", [(5.0, 1.0), (15.0, 3.0), (30.0, 6.0)])
def test_the_table_read_calibration_reads_the_posed_lab_coordinates(size, bound):
    table = soma_isb_table()
    names, template = zero_pose_rest()
    neutral = lab_neutral_rest(names, template)
    index = {name: position for position, name in enumerate(names)}
    frame_of = {segment: frame for frame, segment in SEGMENTS.items()}
    rng = np.random.default_rng(int(size))
    truth = {}

    def posed(chain):
        values = {step["coordinate"]: np.radians(rng.uniform(-size, size, FRAMES)) for step in chain}
        truth.update({name: np.degrees(value) for name, value in values.items()})
        return _chain(chain, values).as_matrix()

    turns = {"pelvis": np.asarray(table["pelvis"]["turn"])}
    isb = {"pelvis": LAB @ posed(table["pelvis"]["chain"])}
    for row in table["joints"].values():  # every parent comes before its children
        turns[frame_of[row["parent"]]] = np.asarray(row["parent_turn"])
        turns[frame_of[row["child"]]] = np.asarray(row["child_turn"])
        isb[frame_of[row["child"]]] = isb[frame_of[row["parent"]]] @ posed(row["chain"])
    world = np.tile(neutral, (FRAMES, 1, 1, 1))
    for frame, matrices in isb.items():
        world[:, index[SEGMENTS[frame]]] = matrices @ turns[frame].T

    motions, _ = _motion_matrices_per_joint(world, neutral, names)
    axes, picks, offsets = fixed_calibration(names, neutral, table)

    assert max(abs(value) for value in offsets.values()) < 1e-6
    for base, (_order, _perm, base_picks) in picks.items():
        for (joint, dof), pick in base_picks.items():
            if joint == "pelvis" and dof == "rotation":
                continue  # read from the direction of travel, never from the decode
            raw = np.degrees(decompose_swing_twist(motions[joint], *(np.asarray(axis) for axis in axes[joint])))
            found = pick["sign"] * raw[:, pick["idx"]] + offsets[(base, dof)]
            coordinate = (table["pelvis"] if joint == "pelvis" else table["joints"][joint])["dofs"][dof]
            rmse = float(np.sqrt(np.mean((found - truth[coordinate]) ** 2)))
            assert rmse < bound, f"{joint}/{dof}: RMSE {rmse:.2f} deg at +-{size} deg"
