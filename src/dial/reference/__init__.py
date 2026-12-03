"""Reference ISB joint angles from a SOMA body: the exact answer a synthetic cohort is calibrated against.

A SOMA body (a Kimodo clip, or any clip on SOMA's rig) carries its segments'
world rotations exactly. `soma_isb_joints.json` is the fixed lookup table
from SOMA segment rotations to every ISB / OpenSim joint angle
(`dial.reference.table`), determined once from SOMA's template body by
`turns` (landmarks from MOTOR's set, `soma_landmarks.json`);
`reference_angles` applies it to a clip; `as_gt_rows` writes them in
the canonical ground-truth CSV schema `dial build-bundle` reads. Nothing here
is fitted.
"""
from dial.reference.angles import MIN_TRAVEL_SPEED, as_gt_rows, chain_coordinates, reference_angles
from dial.reference.frames import landmarks_on_mesh, turns
from dial.reference.job import job_reference
from dial.reference.table import lab_model, lab_neutral_rest, soma_isb_table, table_from_turns

__all__ = ["MIN_TRAVEL_SPEED", "as_gt_rows", "chain_coordinates", "job_reference", "lab_model", "lab_neutral_rest",
           "landmarks_on_mesh", "reference_angles", "soma_isb_table", "table_from_turns", "turns"]
