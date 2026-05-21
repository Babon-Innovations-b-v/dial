"""Pelvis transverse rotation: COM-yaw surrogate (paper §2.2).

The pelvis is the root segment of the kinematic hierarchy, so its
motion matrix is computed against the global rest pose rather than a
parent segment. After the rest-pose correction we apply a heading-
strip rotation so the pelvis transverse-rotation channel of Step 2 is
mathematically zeroed; that channel is then unrecoverable from the
decomposition, and is replaced at extraction time by the signed angle
between the pelvis-forward direction (pre-strip) and the centre-of-
mass travel direction.

This is the only non-Cardan clinical channel — every other DOF goes
through the Step 2 `decompose_custom_axes` path.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


_COM_VELOCITY_CUTOFF_HZ = 6.0
_COM_VELOCITY_BUTTER_ORDER = 2
_COM_VELOCITY_MIN_SAMPLES = 27


def compute_com_velocity(transl: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame COM velocity (m/s) from root translation, low-pass filtered.

    Raw `np.gradient(transl) · fps` amplifies frame-to-frame translation
    jitter from upstream into the COM-yaw signal, which would
    contaminate the pelvis transverse-rotation channel. A 6 Hz zero-
    phase Butterworth low-pass on the translation removes jitter
    without distorting the underlying gait cycle (1–2 Hz walking, up
    to ~3 Hz for jumps / sit-to-stand).

    Falls back to the unfiltered gradient when the signal is shorter
    than the Butterworth padding window or when 6 Hz exceeds Nyquist.
    """
    n = transl.shape[0]
    if n < _COM_VELOCITY_MIN_SAMPLES:
        return np.gradient(transl, axis=0) * fps
    nyquist = fps / 2.0
    wn = _COM_VELOCITY_CUTOFF_HZ / nyquist
    if wn >= 1.0:
        return np.gradient(transl, axis=0) * fps
    b, a = butter(_COM_VELOCITY_BUTTER_ORDER, wn, btype="low")
    transl_smooth = filtfilt(b, a, transl, axis=0)
    return np.gradient(transl_smooth, axis=0) * fps


def pelvis_transverse_rotation_from_yaw(R_pre_heading: np.ndarray,
                                        com_velocity: np.ndarray,
                                        min_speed_m_s: float = 0.05,
                                        ) -> np.ndarray:
    """Body-frame yaw of pelvis relative to COM travel direction (degrees).

    Pelvis-forward in world frame is the third column of
    `R_pre_heading`. Travel direction is horizontal COM velocity. Returns
    the signed angle between them about the world vertical. NaN for
    frames where the input is invalid or COM speed is below
    `min_speed_m_s` (a low-speed gate, below which the travel-direction
    estimate is dominated by noise).
    """
    n = R_pre_heading.shape[0]
    out = np.full(n, np.nan)
    finite = ~np.isnan(R_pre_heading[:, 0, 0])
    if not finite.any():
        return out
    pelvis_fwd = R_pre_heading[:, :, 2]
    pelvis_xz = np.column_stack([pelvis_fwd[:, 0], pelvis_fwd[:, 2]])
    travel_xz = np.column_stack([com_velocity[:, 0], com_velocity[:, 2]])
    speed = np.linalg.norm(travel_xz, axis=1)
    moving = speed >= min_speed_m_s
    a_x, a_z = pelvis_xz[:, 0], pelvis_xz[:, 1]
    b_x, b_z = travel_xz[:, 0], travel_xz[:, 1]
    cross = a_x * b_z - a_z * b_x
    dot = a_x * b_x + a_z * b_z
    angle = np.arctan2(cross, dot)
    mask = finite & moving & np.isfinite(angle)
    out[mask] = np.degrees(angle[mask])
    return out
