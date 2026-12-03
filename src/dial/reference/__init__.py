"""Reference ISB joint angles from a SOMA body: the exact answer a synthetic cohort is calibrated against.

A SOMA body (a Kimodo clip, or any clip on SOMA's rig) carries its segments'
world rotations exactly. `turns` reads, once at the body's bind, the fixed
turn from each SOMA segment to its ISB anatomical frame (landmarks from
MOTOR's set, `soma_landmarks.json`); `reference_angles` carries those frames
through the clip and reads every ISB joint angle; `as_gt_rows` writes them in
the canonical ground-truth CSV schema `dial build-bundle` reads. Nothing here
is fitted.
"""
from dial.reference.angles import JOINTS, MIN_TRAVEL_SPEED, as_gt_rows, reference_angles
from dial.reference.frames import landmarks_on_mesh, turns
from dial.reference.job import job_reference

__all__ = ["JOINTS", "MIN_TRAVEL_SPEED", "as_gt_rows", "job_reference", "landmarks_on_mesh",
           "reference_angles", "turns"]
