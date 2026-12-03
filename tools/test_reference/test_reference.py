"""The reference angles read the ISB joint angle a body was moved through.

Synthetic ground truth: a body standing in the ISB neutral (every anatomical
frame X forward, Y up, Z to the subject's right, in a world whose axes are the
same), each SOMA segment carrying an arbitrary fixed turn to its frame (a lookup
table built by `table_from_turns`), walks
forward at 1.2 m/s. Each case moves one part of it by a rotation written in
world terms with a plain anatomical meaning (the shank's far end swinging
backward is knee flexion, the toes rising is dorsiflexion), never through the
code's own sign table, and the reading must be that angle with the clinical
sign: flexion, adduction, internal rotation and inversion positive on both
sides.

Run: `pytest tools/test_reference/test_reference.py`
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dial.reference import reference_angles
from dial.reference.frames import SEGMENTS
from dial.reference.table import table_from_turns

RATE = 50.0
FRAMES = 20
ANGLE = 30.0
# World axes = the neutral body's anatomical axes.
FORWARD, UP, RIGHT = np.eye(3)
# What moves with each frame when a joint turns (the frame and everything below it).
BELOW = {
    "thorax": ["thorax", "humerus_r", "humerus_l", "forearm_r", "forearm_l"],
    "femur_r": ["femur_r", "tibia_r", "foot_r"], "femur_l": ["femur_l", "tibia_l", "foot_l"],
    "tibia_r": ["tibia_r", "foot_r"], "tibia_l": ["tibia_l", "foot_l"],
    "foot_r": ["foot_r"], "foot_l": ["foot_l"],
    "humerus_r": ["humerus_r", "forearm_r"], "humerus_l": ["humerus_l", "forearm_l"],
    "forearm_r": ["forearm_r"], "forearm_l": ["forearm_l"],
    "pelvis": list(SEGMENTS),
}

# (joint, dof, frame that moves, world axis, turn in degrees, expected reading): the turn's anatomy in words.
CASES = [
    ("hip_R", "flexion", "femur_r", RIGHT, +ANGLE, +ANGLE),         # knee swings forward
    ("hip_L", "flexion", "femur_l", RIGHT, +ANGLE, +ANGLE),
    ("hip_R", "adduction", "femur_r", FORWARD, +ANGLE, +ANGLE),     # right knee swings to the left, inward
    ("hip_L", "adduction", "femur_l", FORWARD, -ANGLE, +ANGLE),     # left knee swings to the right, inward
    ("hip_R", "rotation", "femur_r", UP, +ANGLE, +ANGLE),           # right kneecap turns to the left, inward
    ("hip_L", "rotation", "femur_l", UP, -ANGLE, +ANGLE),           # left kneecap turns to the right, inward
    ("knee_R", "flexion", "tibia_r", RIGHT, -ANGLE, +ANGLE),        # heel swings backward
    ("knee_L", "flexion", "tibia_l", RIGHT, -ANGLE, +ANGLE),
    ("ankle_R", "flexion", "foot_r", RIGHT, +ANGLE, +ANGLE),        # toes rise: dorsiflexion
    ("ankle_L", "flexion", "foot_l", RIGHT, +ANGLE, +ANGLE),
    ("ankle_R", "adduction", "foot_r", FORWARD, +ANGLE, +ANGLE),    # right sole turns to the left: inversion
    ("ankle_L", "adduction", "foot_l", FORWARD, -ANGLE, +ANGLE),    # left sole turns to the right: inversion
    ("trunk", "flexion", "thorax", RIGHT, -ANGLE, -ANGLE),          # chest leans forward: OpenSim's lumbar_extension reads it negative
    ("trunk", "adduction", "thorax", FORWARD, +ANGLE, +ANGLE),      # chest leans to the right (OpenSim's bending)
    ("trunk", "rotation", "thorax", UP, +ANGLE, +ANGLE),            # chest turns to the left (OpenSim's rotation)
    ("shoulder_R", "flexion", "humerus_r", RIGHT, +ANGLE, +ANGLE),  # arm swings forward
    ("shoulder_L", "flexion", "humerus_l", RIGHT, +ANGLE, +ANGLE),
    ("shoulder_R", "adduction", "humerus_r", FORWARD, -ANGLE, -ANGLE),  # right arm lifts out sideways: abduction
    ("shoulder_L", "adduction", "humerus_l", FORWARD, +ANGLE, -ANGLE),  # left arm lifts out sideways: abduction
    ("shoulder_R", "rotation", "humerus_r", UP, +ANGLE, +ANGLE),    # right arm turns inward
    ("shoulder_L", "rotation", "humerus_l", UP, -ANGLE, +ANGLE),
    ("elbow_R", "flexion", "forearm_r", RIGHT, +ANGLE, +ANGLE),     # hand rises forward
    ("elbow_L", "flexion", "forearm_l", RIGHT, +ANGLE, +ANGLE),
    ("pelvis", "flexion", "pelvis", RIGHT, -ANGLE, -ANGLE),         # pelvis tips forward: OpenSim's tilt reads it negative
    ("pelvis", "adduction", "pelvis", FORWARD, +ANGLE, +ANGLE),     # OpenSim's list
    ("pelvis", "rotation", "pelvis", UP, +ANGLE, +ANGLE),           # pelvis turns left of the way it walks
]


@pytest.mark.parametrize("joint, dof, moved, axis, turn, expected", CASES)
def test_the_reference_reads_the_angle_a_body_was_moved_through(joint, dof, moved, axis, turn, expected):
    rng = np.random.default_rng(len(joint) * 31 + len(dof))
    segments = sorted(set(SEGMENTS.values()))
    turns = {frame: Rotation.random(random_state=rng.integers(1 << 30)).as_matrix() for frame in SEGMENTS}
    # Only rotations matter to a joint angle, so a part is turned in place; the pelvis turns everything above it.
    motion = Rotation.from_rotvec(np.radians(turn) * axis).as_matrix()
    isb = {frame: np.tile(np.eye(3), (FRAMES, 1, 1)) for frame in SEGMENTS}
    for frame in BELOW[moved]:
        isb[frame] = motion @ isb[frame]
    worlds = np.tile(np.eye(4), (FRAMES, len(segments), 1, 1))
    for frame, segment in SEGMENTS.items():
        worlds[:, segments.index(segment), :3, :3] = isb[frame] @ turns[frame].T
    hips = np.outer(np.arange(FRAMES) / RATE * 1.2, FORWARD)
    worlds[:, segments.index(SEGMENTS["pelvis"]), :3, 3] = hips

    found = reference_angles(segments, worlds, RATE, table_from_turns(turns), up=UP, forward=FORWARD)

    np.testing.assert_allclose(found[joint][dof], expected, atol=1e-6)
    for other_joint, dofs in found.items():
        for other_dof, values in dofs.items():
            if (other_joint, other_dof) != (joint, dof) and not (moved == "pelvis" and other_joint != "pelvis"):
                np.testing.assert_allclose(values, 0.0, atol=1e-6, err_msg=f"{other_joint}/{other_dof} moved")
