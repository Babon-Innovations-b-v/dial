"""Step 1 + Step 3 orchestration (paper §2.2).

Step 1 (`_motion_matrices_per_joint`) isolates the joint motion via
`R_motion = R_local · R_rest_local⁻¹` per joint. Step 2 happens in
`decompose.decompose_custom_axes`. Step 3 (`_decompose_one`) applies
the per-DOF linear projection

    θ = w₁·c₀ + w₂·c₁ + w₃·c₂ + δ

to produce the clinical joint angle, then a 6 Hz Butterworth low-pass
filters the output to remove per-frame body-model jitter.

Public surface:

- `extract_clinical_angles(...)` — Step 1 → Step 2 → Step 3 + filter.
- `extract_motion_matrices_per_joint(...)` — Step 1 only (raw `R_motion`).
- `extract_joint_positions_per_joint(...)` — per-joint world-frame
  positions (for sync alignment against marker data).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from movalytics.kinematics.decompose import decompose_custom_axes, decompose_swing_twist
from movalytics.kinematics.pelvis import pelvis_transverse_rotation_from_yaw
from movalytics.kinematics.rotations import project_so3, safe_rot_inv
from movalytics.mapping import JointMapping, Mapping, load_mapping
from movalytics.calibrations import load_calibration
from movalytics.signals.filter import lowpass


# Joint hierarchy: (joint_name, parent_segment, child_segment).
# Names follow the SOMA skeleton convention; segments map to the
# parent/child rigid bodies the body-model estimator emits per-frame
# rotation matrices for. The pelvis is the root (no parent).
_JOINT_PAIRS: list[tuple[str, str | None, str]] = [
    ("pelvis",     None,            "Hips"),
    # Trunk references pelvis->chest (the whole back), matching the patent
    # (para 78: trunk angles from the pelvis parent and chest child) and the
    # OpenSim reference, which collapses the back into one lumbar joint =
    # thorax vs pelvis. Hips->Spine1 measured only the lower spine and
    # under-read the trunk.
    ("trunk",      "Hips",          "Chest"),
    ("hip_R",      "Hips",          "RightLeg"),
    ("hip_L",      "Hips",          "LeftLeg"),
    ("knee_R",     "RightLeg",      "RightShin"),
    ("knee_L",     "LeftLeg",       "LeftShin"),
    ("ankle_R",    "RightShin",     "RightFoot"),
    ("ankle_L",    "LeftShin",      "LeftFoot"),
    ("shoulder_R", "Chest",         "RightArm"),
    ("shoulder_L", "Chest",         "LeftArm"),
    ("elbow_R",    "RightArm",      "RightForeArm"),
    ("elbow_L",    "LeftArm",       "LeftForeArm"),
    ("wrist_R",    "RightForeArm",  "RightHand"),
    ("wrist_L",    "LeftForeArm",   "LeftHand"),
]

_JOINT_PREFIX = {
    "pelvis": "pelvis", "trunk": "trunk",
    "hip_R": "hip", "hip_L": "hip",
    "knee_R": "knee", "knee_L": "knee",
    "ankle_R": "ankle", "ankle_L": "ankle",
    "shoulder_R": "shoulder", "shoulder_L": "shoulder",
    "elbow_R": "elbow", "elbow_L": "elbow",
    "wrist_R": "wrist", "wrist_L": "wrist",
}

_DOF_SUFFIX = {
    "flexion": "flex", "adduction": "abd",
    "rotation": "rot", "deviation": "dev",
}


# ── internal helpers --------------------------------------------------------

def _motion_matrices_per_joint(
    global_rots: np.ndarray,
    rest_global_rots: np.ndarray,
    joint_names: list[str],
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Per-joint R_motion plus the pelvis pre-heading-strip matrix.

    `R_motion = R_local · inv(R_rest_local)`, where
    `R_local = R_parent.T · R_child` for non-root joints. For the
    pelvis (root, no parent) `R_local = R_global · inv(R_rest_global)`
    and a heading-strip rotation is then applied to produce the
    tilt / obliquity channels; the pre-strip matrix is also returned
    for the COM-yaw transverse-rotation path.
    """
    name_to_idx = {n: i for i, n in enumerate(joint_names)}
    n_frames = global_rots.shape[0]
    out: dict[str, np.ndarray] = {}
    pelvis_pre: np.ndarray | None = None

    for joint_name, parent_name, child_name in _JOINT_PAIRS:
        ci = name_to_idx.get(child_name)
        if ci is None:
            continue
        mats = np.full((n_frames, 3, 3), np.nan)

        if parent_name is None:
            # Root (pelvis): heading-strip after rest-pose correction.
            mats_pre = np.full((n_frames, 3, 3), np.nan)
            r_rest_inv = safe_rot_inv(rest_global_rots[ci])
            for fi in range(n_frames):
                r_motion = global_rots[fi, ci] @ r_rest_inv
                r_motion = project_so3(r_motion)
                det = np.linalg.det(r_motion)
                if not np.isfinite(det) or det <= 0.1:
                    continue
                mats_pre[fi] = r_motion
                fwd = r_motion[:, 2]
                heading = np.arctan2(fwd[0], fwd[2])
                c, s = np.cos(-heading), np.sin(-heading)
                r_heading_inv = np.array(
                    [[c, 0, s], [0, 1, 0], [-s, 0, c]]
                )
                mats[fi] = r_heading_inv @ r_motion
            pelvis_pre = mats_pre
        else:
            pi = name_to_idx.get(parent_name)
            if pi is None:
                continue
            r_rest_local = rest_global_rots[pi].T @ rest_global_rots[ci]
            r_rest_local_inv = safe_rot_inv(r_rest_local)
            for fi in range(n_frames):
                r_local = global_rots[fi, pi].T @ global_rots[fi, ci]
                r_motion = r_local @ r_rest_local_inv
                r_motion = project_so3(r_motion)
                det = np.linalg.det(r_motion)
                if np.isfinite(det) and det > 0.1:
                    mats[fi] = r_motion
        out[joint_name] = mats
    return out, pelvis_pre


def _decompose_one(R_motion: np.ndarray, jm: JointMapping,
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Apply the joint's calibration to its R_motion sequence.

    Returns:
        q_deg : (N, 3) — sign + offset (+ weights, when present) applied
                per the joint mapping. Index `i` is the DOF whose
                `component_index == i`.
        lock  : (N,) bool — true when `|cos(beta_middle)| < lock_threshold`.

    NaN R or det ≤ 0.5 frames propagate NaN to q_deg and False to lock.
    """
    n = R_motion.shape[0]
    q_deg = np.full((n, 3), np.nan)
    lock = np.zeros(n, dtype=bool)
    finite = ~np.isnan(R_motion).any(axis=(1, 2))
    if not finite.any():
        return q_deg, lock
    dets = np.full(n, np.nan)
    dets[finite] = np.linalg.det(R_motion[finite])
    valid = finite & np.isfinite(dets) & (dets > 0.5)
    if not valid.any():
        return q_deg, lock
    R_clean = R_motion[valid]
    if jm.axes is not None:
        e1, e2, e3 = (np.asarray(a, dtype=float) for a in jm.axes)
        if jm.decomposition == "swing_twist":
            q_raw_rad = decompose_swing_twist(R_clean, e1, e2, e3)
        else:
            q_raw_rad = decompose_custom_axes(R_clean, e1, e2, e3)
        q_raw = np.degrees(q_raw_rad)
    else:
        q_raw = Rotation.from_matrix(R_clean).as_euler(jm.order, degrees=True)
    # Apply per-DOF calibration. Two forms:
    #   weights present → vector:  PRED = sign · (weights · q_raw) + offset
    #   else (legacy)   → scalar:  PRED = scale · sign · q_raw[idx] + offset
    q_processed = np.zeros_like(q_raw)
    for dof in jm.dofs:
        i = dof.component_index
        if dof.weights is not None:
            w = np.asarray(dof.weights, dtype=float)
            q_processed[:, i] = dof.sign * (q_raw @ w) + dof.offset
        else:
            q_processed[:, i] = dof.scale * dof.sign * q_raw[:, i] + dof.offset
    q_deg[valid] = q_processed
    # Lock detection.
    if jm.decomposition == "swing_twist":
        # Swing-twist: the twist channel is ill-defined only as the swing
        # angle approaches 180° (bone axis fully reversed). Flag near that,
        # not the mid-range. swing magnitude ≈ hypot(swing·e2, swing·e3).
        swing_mag = np.radians(np.hypot(q_raw[:, 1], q_raw[:, 2]))
        lock[valid] = (np.abs(np.sin(swing_mag)) < jm.lock_threshold) & (np.cos(swing_mag) < 0)
    else:
        # Cardan middle-axis gimbal: Tait-Bryan locks at β ≈ ±90° (|cos β| → 0);
        # proper-Euler (repeated outer axis, e1 ≈ e3) locks at β ≈ 0/180°
        # (|sin β| → 0), so the test flips.
        beta_rad = np.radians(q_raw[:, 1])
        proper_euler = (jm.axes is not None
                        and abs(float(np.asarray(jm.axes[0], dtype=float)
                                      @ np.asarray(jm.axes[2], dtype=float))) > 0.99)
        if proper_euler:
            lock[valid] = np.abs(np.sin(beta_rad)) < jm.lock_threshold
        else:
            lock[valid] = np.abs(np.cos(beta_rad)) < jm.lock_threshold
    return q_deg, lock


# ── public entry points -----------------------------------------------------

def extract_motion_matrices_per_joint(
    global_rots: np.ndarray,
    rest_global_rots: np.ndarray,
    joint_names: list[str],
    fps: float,
) -> dict[str, pd.DataFrame]:
    """Emit raw R_motion (3×3) per joint pair, no calibration applied.

    Sister entry point to `extract_clinical_angles`. The 9 rotation-
    matrix elements per frame become 9 columns `r00..r22` so a
    downstream test gate can re-fit calibration parameters under any
    Cardan order without re-running the body-model worker.
    """
    n_frames = global_rots.shape[0]
    time_s = np.arange(n_frames) / fps
    mats, _ = _motion_matrices_per_joint(global_rots, rest_global_rots, joint_names)
    out: dict[str, pd.DataFrame] = {}
    for joint, m in mats.items():
        data = {"time_s": time_s}
        for i in range(3):
            for j in range(3):
                data[f"r{i}{j}"] = m[:, i, j]
        out[joint] = pd.DataFrame(data)
    return out


def extract_joint_positions_per_joint(
    joint_coords: np.ndarray,
    joint_names: list[str],
    fps: float,
) -> dict[str, pd.DataFrame]:
    """Emit 3D joint positions (m, world frame) per joint pair.

    Given a body-model output of shape `(N, J, 3)` of per-segment world
    coordinates, exports the position of the CHILD segment of each
    `_JOINT_PAIRS` entry — the kinematically meaningful "joint centre"
    location, useful for sync alignment against marker-based references.

    Joints whose child segment is absent from `joint_names` are skipped
    silently. Frames with NaN propagate.
    """
    n_frames = joint_coords.shape[0]
    time_s = np.arange(n_frames) / fps
    name_to_idx = {n: i for i, n in enumerate(joint_names)}
    out: dict[str, pd.DataFrame] = {}
    for joint_name, _parent_name, child_name in _JOINT_PAIRS:
        ci = name_to_idx.get(child_name)
        if ci is None or ci >= joint_coords.shape[1]:
            continue
        positions = joint_coords[:, ci, :]
        out[joint_name] = pd.DataFrame({
            "time_s": time_s,
            "pos_x": positions[:, 0],
            "pos_y": positions[:, 1],
            "pos_z": positions[:, 2],
        })
    return out


def extract_clinical_angles(
    global_rots: np.ndarray,
    rest_global_rots: np.ndarray,
    joint_names: list[str],
    fps: float,
    com_velocity: np.ndarray | None = None,
    mapping: Mapping | None = None,
    mapping_path: Path | None = None,
    apply_lowpass_filter: bool = True,
) -> dict[str, pd.DataFrame]:
    """Full pipeline: per-segment rotations → clinical joint angles.

    Parameters
    ----------
    global_rots : (N, J, 3, 3)
        World-frame rotation matrices per segment per frame.
    rest_global_rots : (J, 3, 3)
        World-frame rotation matrices for the body model's rest pose.
    joint_names : list of J strings
        Segment names in the same order as `global_rots`'s J axis.
    fps : float
        Sampling rate (Hz).
    com_velocity : (N, 3), optional
        Centre-of-mass velocity in m/s. Only consumed by the pelvis
        transverse-rotation channel (`source: "com_yaw"`).
    mapping : Mapping, optional
        Calibration to apply. If absent, loads `mapping_path` or the
        bundled production calibration.
    mapping_path : Path, optional
        Explicit calibration JSON path; ignored if `mapping` is given.
    apply_lowpass_filter : bool, default True
        6 Hz Butterworth low-pass on each clinical channel. Disable for
        unit tests that need exact Cardan math on synthetic inputs.

    Returns
    -------
    dict[joint_name, DataFrame]
        One DataFrame per joint. Each has `time_s`, one column per
        non-informational DOF (`<prefix>_<dof_short>_deg`), one column
        suffixed `_info` per informational DOF, and a
        `<prefix>_lock_flag` int column.
    """
    if mapping is None:
        mapping = load_mapping(mapping_path) if mapping_path else load_calibration()

    n_frames = global_rots.shape[0]
    time_s = np.arange(n_frames) / fps
    mats, pelvis_pre = _motion_matrices_per_joint(
        global_rots, rest_global_rots, joint_names
    )

    result: dict[str, pd.DataFrame] = {}
    for joint_name in (jp[0] for jp in _JOINT_PAIRS):
        if joint_name not in mats or joint_name not in mapping.joints:
            continue
        jm = mapping.joints[joint_name]
        prefix = _JOINT_PREFIX[joint_name]
        q_deg, lock = _decompose_one(mats[joint_name], jm)
        data: dict[str, np.ndarray] = {"time_s": time_s}
        for dof in jm.dofs:
            i = dof.component_index
            channel = q_deg[:, i].copy()
            if dof.source == "com_yaw":
                # Pelvis transverse-rotation special path.
                if pelvis_pre is None or com_velocity is None:
                    channel = np.full(n_frames, np.nan)
                else:
                    raw = pelvis_transverse_rotation_from_yaw(pelvis_pre, com_velocity)
                    channel = dof.scale * dof.sign * raw + dof.offset
            else:
                # NaN out locked frames before the low-pass: the Cardan
                # output is ill-conditioned on off-axis DOFs near lock,
                # and leaving those frames finite would smear their
                # noise into the ~10-frame Butterworth neighbourhood.
                # The low-pass already interpolates over NaN gaps, so
                # masking is the cleanest hand-off.
                channel = np.where(lock, np.nan, channel)
            if apply_lowpass_filter:
                channel = lowpass(channel, fps)
            short = _DOF_SUFFIX.get(dof.name, dof.name)
            col = f"{prefix}_{short}_deg"
            if dof.informational:
                col = col + "_info"
            data[col] = channel
        data[f"{prefix}_lock_flag"] = lock.astype(int)
        result[joint_name] = pd.DataFrame(data)

    return result
