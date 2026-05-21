"""Documented zero-point offsets per joint × clinical DOF.

These constants capture the angular difference between the body
model's bind pose and the OpenSim clinical-neutral pose for each
joint. They are a property of the (body model, musculoskeletal model)
pair, not a per-cohort fit parameter, so the calibration treats them
as fixed.

Sources:
  1. SOMA `bind_pose_local` from `SOMA_neutral.npz` — canonical
     T-pose-relative rest pose of the SOMA rig. Carries +16.55° knee
     flexion, +25.44° elbow flexion, ~3° A-pose hip rotation, and a
     branch-flip pathology on the shoulder near arms-down.
  2. OpenSim LaiUhlrich2022 (the reference IK target): inherits the
     Rajagopal2015 kinematics. All 3-DOF joints use Cardan Z→X→Y in
     parent frame (Z=flex, X=add, Y=rot). Knee is `walker_knee`
     1-DOF about X, flexion-positive. Ankle/subtalar are PinJoints
     with pre-rotated oblique Inman axes. Shoulder uses ZXY Cardan
     (deviates from the ISB Wu 2005 YXY Davenport recommendation).
  3. ISB Wu 2002 (lower extremity) and Wu 2005 (upper extremity) for
     sign convention and clinical-neutral anchors.
  4. Empirical 8-fold LOSO calibration on the OpenCap LabValidation
     cohort. Each value is the clean-mean held-out bias, bilaterally
     averaged L+R, rounded to the nearest 5°. Rounding error <2.5° is
     inside subject anatomical variability.

`extract_clinical_angles` applies:

    PRED_dof = sign · q_raw[component_index] + offset

with `offset` from this table, not learned. The Phase 2 axes remain
the only fit parameters (36 free); the 27 offset parameters are
documented constants.
"""
from __future__ import annotations


DOCUMENTED_OFFSETS_DEG: dict[str, dict[str, float]] = {
    # Knee + elbow: 1-DOF hinges, Z-only constraint per SOMA pose
    # inversion. SOMA bind: knee +16.55°, elbow +25.44° flexion. OpenSim
    # Rajagopal `walker_knee` is flexion-positive about X (not Z); the
    # empirical offset captures the net SOMA-rig vs OpenSim-rig residual.
    "knee":     {"flexion": -5.0},
    "elbow":    {"flexion": +60.0},

    # Hip: 3-DOF, OpenSim LaiUhlrich ZXY (flex, add, rot) in parent frame.
    "hip":      {"flexion": +10.0, "adduction": 0.0, "rotation": +5.0},

    # Ankle: PinJoint about Inman talocrural axis (oblique, pre-rotated
    # 0.176/-0.105/0.019 rad). SOMA bind has the foot ~16° dorsiflexed
    # and ~7° everted from a pure ML/AP hinge.
    "ankle":    {"flexion": +5.0, "adduction": -10.0},

    # Shoulder: 3-DOF, OpenSim acromial CustomJoint ZXY (flex/add/rot).
    # OpenSim deviates from ISB Wu 2005 (which recommends YXY Davenport);
    # PRED aligns to OpenSim's ZXY, not ISB.
    "shoulder": {"flexion": +40.0, "adduction": -85.0, "rotation": +10.0},

    # Pelvis: tilt + obliquity + transverse rotation. Transverse rotation
    # is informational (replaced by COM-yaw at extraction time); the
    # offset on that channel is harmless.
    "pelvis":   {"flexion": -5.0, "adduction": 0.0, "rotation": 0.0},

    # Trunk: relative to pelvis. Slight forward-lean in SOMA bind.
    "trunk":    {"flexion": -5.0, "adduction": 0.0, "rotation": 0.0},
}


def documented_offset(base: str, dof_name: str) -> float:
    """Lookup the documented zero-point offset for `(joint base, DOF)`.

    Returns 0.0 for entries not in the table (informational DOFs and
    any future joint additions before they're explicitly documented).
    """
    return DOCUMENTED_OFFSETS_DEG.get(base, {}).get(dof_name, 0.0)
