"""A GEM-X SOMA body becomes a trial file whose rotations and frame numbers are the body's own.

Synthetic ground truth: a soma.npz of SOMA's 78 joints with known random world
rotations and, when it carries one, a known random rest of its own, starting
`start` seconds into its video at GEM-X's 30 Hz. The trial file must carry
those rotations unchanged, the recording's own rest (else SOMA's template zero
pose), and each frame's number on the reference's clock; `build-bundle`'s
reader must give the knee's R_motion = (R_thigh^T R_shin)(rest's)^-1.

Run: `pytest tools/test_from_soma/test_from_soma.py`
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dial.sources.gemx import read_npz
from dial.sources.soma_npz import trial_from_soma, zero_pose_rest


@pytest.mark.parametrize("start, rate, first_frame, own_rest",
                         [(0.0, 30.0, 0, True), (2.0, 30.0, 60, True), (1.0, 60.0, 60, True), (0.0, 30.0, 0, False)])
def test_a_soma_body_becomes_a_trial_with_its_own_rotations_and_frames(tmp_path, start, rate, first_frame, own_rest):
    names, rest = zero_pose_rest()
    frames = 12
    world = np.tile(np.eye(4), (frames, len(names), 1, 1))
    world[..., :3, :3] = Rotation.random(frames * len(names), random_state=7).as_matrix().reshape(frames, len(names), 3, 3)
    soma = tmp_path / "soma.npz"
    extra = {}
    if own_rest:
        rest = Rotation.random(len(names), random_state=11).as_matrix()
        extra["rest"] = np.tile(np.eye(4), (len(names), 1, 1))
        extra["rest"][:, :3, :3] = rest
    np.savez(soma, names=np.array(names), world=world, start=start, **extra)

    out = trial_from_soma(soma, tmp_path / "Subject101" / "squat_b01_Cam1.npz", rate)

    trial = np.load(out)
    np.testing.assert_array_equal(trial["global_rots"], world[..., :3, :3])
    np.testing.assert_array_equal(trial["rest_global_rots"], rest)
    assert trial["frame_idx"][0] == first_frame
    assert trial["frame_idx"][1] - trial["frame_idx"][0] == round(rate / 30.0)
    rows = read_npz(out, 101, "squat_b01", "Cam1")
    knee = [row for row in rows if row["joint"] == "knee_R" and row["frame_idx"] == first_frame][0]
    thigh, shin = names.index("RightLeg"), names.index("RightShin")
    expected = (world[0, thigh, :3, :3].T @ world[0, shin, :3, :3]) @ (rest[thigh].T @ rest[shin]).T
    assert np.allclose([knee[f"r{i}{j}"] for i in range(3) for j in range(3)], expected.ravel())
