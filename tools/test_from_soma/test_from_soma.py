"""A GEM-X SOMA body becomes a trial file whose rotations and frame numbers are the body's own.

Synthetic ground truth: a soma.npz of SOMA's 78 joints with known random world
rotations, starting `start` seconds into its video at GEM-X's 30 Hz. The trial
file must carry those rotations unchanged, production's zero-pose rest, and
each frame's number on the reference's clock; `build-bundle`'s reader must
read the same rotations back.

Run: `pytest tools/test_from_soma/test_from_soma.py`
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dial.sources.gemx import read_npz
from dial.sources.soma_npz import trial_from_soma, zero_pose_rest


@pytest.mark.parametrize("start, rate, first_frame", [(0.0, 30.0, 0), (2.0, 30.0, 60), (1.0, 60.0, 60)])
def test_a_soma_body_becomes_a_trial_with_its_own_rotations_and_frames(tmp_path, start, rate, first_frame):
    names, rest = zero_pose_rest()
    frames = 12
    world = np.tile(np.eye(4), (frames, len(names), 1, 1))
    world[..., :3, :3] = Rotation.random(frames * len(names), random_state=7).as_matrix().reshape(frames, len(names), 3, 3)
    soma = tmp_path / "soma.npz"
    np.savez(soma, names=np.array(names), world=world, start=start)

    out = trial_from_soma(soma, tmp_path / "Subject101" / "squat_b01_Cam1.npz", rate)

    trial = np.load(out)
    np.testing.assert_array_equal(trial["global_rots"], world[..., :3, :3])
    np.testing.assert_array_equal(trial["rest_global_rots"], rest)
    assert trial["frame_idx"][0] == first_frame
    assert trial["frame_idx"][1] - trial["frame_idx"][0] == round(rate / 30.0)
    rows = read_npz(out, 101, "squat_b01", "Cam1")
    knee = [row for row in rows if row["joint"] == "knee_R" and row["frame_idx"] == first_frame][0]
    expected = world[0, names.index("RightShin"), :3, :3]
    assert np.allclose([knee[f"r{i}{j}"] for i in range(3) for j in range(3)], expected.ravel())
