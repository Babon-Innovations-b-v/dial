"""A GEM-X SOMA body becomes a trial file whose rotations and frame numbers are the body's own.

Synthetic ground truth: a soma.npz of SOMA's 78 joints with known random world
rotations and, when it carries one, a known random rest of its own, starting
`start` seconds into its video at GEM-X's 30 Hz; its first frame stands in the
lab model's neutral, every ISB frame on the world's axes (each segment's world
rotation = lab axes @ its table turn transposed). The trial file must carry
the rotations unchanged and each frame's number on the reference's clock (a
reference faster than the video gets every one of its frames, slerped between
the video's, so validation filters it at its true rate); the
segments outside the SOMA -> lab table keep the recording's own rest (else
SOMA's template zero pose); and `build-bundle`'s reader must give the knee's
motion from that neutral: the identity on the first frame, and on the next
(R_thigh^T R_shin)(neutral's)^-1.

Run: `pytest tools/test_from_soma/test_from_soma.py`
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dial.reference import soma_isb_table
from dial.sources.gemx import read_npz
from dial.sources.soma_npz import trial_from_soma, zero_pose_rest

LAB = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # forward, up, right in SOMA's world


def _neutral(names):
    """Each table segment's world rotation with its ISB frame on the world's axes."""
    table, found = soma_isb_table(), {}
    found[table["pelvis"]["segment"]] = LAB @ np.asarray(table["pelvis"]["turn"]).T
    for row in table["joints"].values():
        found[row["parent"]] = LAB @ np.asarray(row["parent_turn"]).T
        found[row["child"]] = LAB @ np.asarray(row["child_turn"]).T
    return found


@pytest.mark.parametrize("start, rate, first_frame, own_rest",
                         [(0.0, 30.0, 0, True), (2.0, 30.0, 60, True), (1.0, 60.0, 60, True), (0.0, 30.0, 0, False)])
def test_a_soma_body_becomes_a_trial_with_its_own_rotations_and_frames(tmp_path, start, rate, first_frame, own_rest):
    names, rest = zero_pose_rest()
    neutral = _neutral(names)
    frames = 12
    world = np.tile(np.eye(4), (frames, len(names), 1, 1))
    world[..., :3, :3] = Rotation.random(frames * len(names), random_state=7).as_matrix().reshape(frames, len(names), 3, 3)
    for segment, rotation in neutral.items():
        world[0, names.index(segment), :3, :3] = rotation
    soma = tmp_path / "soma.npz"
    extra = {}
    if own_rest:
        rest = Rotation.random(len(names), random_state=11).as_matrix()
        extra["rest"] = np.tile(np.eye(4), (len(names), 1, 1))
        extra["rest"][:, :3, :3] = rest
    np.savez(soma, names=np.array(names), world=world, start=start, **extra)

    out = trial_from_soma(soma, tmp_path / "Subject101" / "squat_b01_Cam1.npz", rate)

    trial = np.load(out)
    step = round(rate / 30.0)
    hand = names.index("RightHand")
    np.testing.assert_allclose(trial["rest_global_rots"][hand], rest[hand])
    assert trial["frame_idx"][0] == first_frame
    if step == 1:
        np.testing.assert_array_equal(trial["global_rots"], world[..., :3, :3])
    else:  # a faster reference gets every one of its frames, the video's own frames exactly, slerp between
        np.testing.assert_array_equal(np.diff(trial["frame_idx"]), 1)
        assert len(trial["frame_idx"]) == (frames - 1) * step + 1
        np.testing.assert_allclose(trial["global_rots"][::step], world[..., :3, :3], atol=1e-9)
        halfway = Rotation.from_matrix(world[0, hand, :3, :3]) * Rotation.from_rotvec(
            (Rotation.from_matrix(world[0, hand, :3, :3]).inv() * Rotation.from_matrix(world[1, hand, :3, :3]))
            .as_rotvec() / step)
        np.testing.assert_allclose(trial["global_rots"][1, hand], halfway.as_matrix(), atol=1e-9)
    rows = read_npz(out, 101, "squat_b01", "Cam1")
    knee = {row["frame_idx"]: np.array([row[f"r{i}{j}"] for i in range(3) for j in range(3)]).reshape(3, 3)
            for row in rows if row["joint"] == "knee_R"}
    np.testing.assert_allclose(knee[first_frame], np.eye(3), atol=1e-6)
    thigh, shin = names.index("RightLeg"), names.index("RightShin")
    expected = (world[1, thigh, :3, :3].T @ world[1, shin, :3, :3]) @ (neutral["RightLeg"].T @ neutral["RightShin"]).T
    np.testing.assert_allclose(knee[first_frame + step], expected, atol=1e-6)
