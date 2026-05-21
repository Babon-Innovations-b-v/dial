"""Clinical-angle extraction — the three steps from paper §2.2.

Given per-segment rotation matrices that a parametric body model
emits per frame, the procedure is:

  **Step 1 — isolate the joint motion.**
    `R_motion = R_local · R_rest_local⁻¹` per joint, where
    `R_local = R_parent.T · R_child`. Lives in
    `_motion_matrices_per_joint` inside `extract.py`.

  **Step 2 — decompose along calibrated axes.**
    Solve `R_motion = R(e₃, c₂) · R(e₂, c₁) · R(e₁, c₀)` for the three
    magnitudes `(c₀, c₁, c₂)`. Closed-form, non-iterative; lives in
    `decompose.decompose_custom_axes`.

  **Step 3 — produce the clinical joint angle.**
    `θ = w₁·c₀ + w₂·c₁ + w₃·c₂ + δ` per (joint, clinical joint angle).
    Lives in `_decompose_one` inside `extract.py`.

The pelvis transverse rotation (one DOF) is sourced from a centre-of-
mass-yaw surrogate instead of Step 2 — that path lives in `pelvis.py`.

Public surface:

- `extract_clinical_angles(global_rots, rest_global_rots, joint_names, fps, ...)`
  — full pipeline: Step 1 → Step 2 → Step 3 + low-pass filtering.
- `extract_motion_matrices_per_joint(...)` — emit raw `R_motion` per
  joint per frame (Step 1 only).
- `extract_joint_positions_per_joint(...)` — per-joint world-frame
  positions (for sync alignment against marker data).
- `pelvis_transverse_rotation_from_yaw(R_pre_heading, com_velocity)`
  — the COM-yaw surrogate for the one non-Cardan DOF.

Most callers import only `extract_clinical_angles`.
"""
from movalytics.kinematics.extract import (
    extract_clinical_angles,
    extract_joint_positions_per_joint,
    extract_motion_matrices_per_joint,
)
from movalytics.kinematics.pelvis import (
    compute_com_velocity,
    pelvis_transverse_rotation_from_yaw,
)

__all__ = [
    "compute_com_velocity",
    "extract_clinical_angles",
    "extract_joint_positions_per_joint",
    "extract_motion_matrices_per_joint",
    "pelvis_transverse_rotation_from_yaw",
]
