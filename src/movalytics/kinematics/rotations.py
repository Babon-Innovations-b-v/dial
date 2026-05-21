"""Pure-math helpers for rotation matrices and angle extraction.

No knowledge of joints, calibration, or signals — just SO(3) algebra.
This is the lowest layer of `kinematics/`; sibling modules
(`decompose`, `pelvis`, `extract`) consume these helpers.
"""
from __future__ import annotations

import numpy as np


def safe_rot_inv(R: np.ndarray) -> np.ndarray:
    """Inverse (= transpose) of a near-rotation, or identity for degenerates.

    Used at the rest-pose-correction step where a rare degenerate
    rest-pose matrix would otherwise produce NaN through the whole
    chain. The fallback to identity is intentional — a degenerate rest
    pose is a body-model bug, not a runtime input the extraction is
    expected to handle.
    """
    det = np.linalg.det(R)
    if np.isfinite(det) and abs(det) > 0.5:
        return R.T
    return np.eye(3)


def project_so3(R: np.ndarray) -> np.ndarray:
    """SVD-project a near-rotation onto SO(3).

    R_motion is built from products `R_parent.T @ R_child @ R_rest^-1`.
    With float32 inputs the result has det drift on the order of 1e-3
    and orthogonality residual on the order of 1e-4 — small but enough
    to bias the closed-form cone-intersection on the small fraction of
    frames near the cone boundary. Projecting to the closest proper
    rotation removes that systemic float32 leak. NaN-tolerant.
    """
    if not np.all(np.isfinite(R)):
        return R
    U, _, Vt = np.linalg.svd(R)
    d = np.sign(np.linalg.det(U @ Vt))
    if d == 0:
        d = 1.0
    M = np.eye(3)
    M[2, 2] = d
    return U @ M @ Vt


def project_so3_batch(mats: np.ndarray) -> np.ndarray:
    """Vectorised closest-proper-rotation projection over `(N, 3, 3)`.

    Equivalent to `project_so3` applied frame-by-frame but vectorised
    via batched SVD. Used by `bundle.iter_pred_matrices` to project
    rotation matrices read from the parquet store, since the bundle
    stores raw float32 entries from upstream estimators.
    """
    if mats.size == 0:
        return mats
    finite = np.all(np.isfinite(mats), axis=(1, 2))
    if not finite.any():
        return mats
    out = mats.copy()
    M = mats[finite]
    U, _, Vt = np.linalg.svd(M)
    dets = np.linalg.det(np.einsum("nij,njk->nik", U, Vt))
    flip = np.sign(dets)
    flip[flip == 0] = 1.0
    D = np.zeros_like(U)
    D[:, 0, 0] = 1.0
    D[:, 1, 1] = 1.0
    D[:, 2, 2] = flip
    out[finite] = np.einsum("nij,njk,nkl->nil", U, D, Vt)
    return out


def rodrigues(theta: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Rotation matrices for angle θ (rad) about a unit `axis`.

    Vectorised across `theta` of shape `(N,)`. `axis` is `(3,)`.
    Returns `(N, 3, 3)` via the Rodrigues formula.
    """
    c = np.cos(theta)
    s = np.sin(theta)
    v = 1.0 - c
    ax, ay, az = axis
    n = theta.shape[0]
    R = np.empty((n, 3, 3))
    R[:, 0, 0] = c + ax * ax * v
    R[:, 0, 1] = ax * ay * v - az * s
    R[:, 0, 2] = ax * az * v + ay * s
    R[:, 1, 0] = ay * ax * v + az * s
    R[:, 1, 1] = c + ay * ay * v
    R[:, 1, 2] = ay * az * v - ax * s
    R[:, 2, 0] = az * ax * v - ay * s
    R[:, 2, 1] = az * ay * v + ax * s
    R[:, 2, 2] = c + az * az * v
    return R


def signed_angle_about_axis(v_from: np.ndarray, v_to: np.ndarray,
                            axis: np.ndarray) -> np.ndarray:
    """Signed angle (rad) that rotates `v_from` onto `v_to` about `axis`.

    Inputs of shape `(N, 3)` and `(3,)`. Assumes both vectors lie on
    the same cone around `axis` (`v_from·axis ≈ v_to·axis`); otherwise
    returns the angle between their projections onto the plane
    perpendicular to `axis`. Returns 0 where either projection is
    collinear with axis.
    """
    pf = v_from - (v_from @ axis)[..., None] * axis
    pt = v_to - (v_to @ axis)[..., None] * axis
    sin_a = np.einsum("ij,j->i", np.cross(pf, pt), axis)
    cos_a = np.einsum("ij,ij->i", pf, pt)
    return np.arctan2(sin_a, cos_a)


def twist_about_axis(R: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Rotation angle (rad) of `R` about `axis`, assuming `R = R(axis, θ)`.

    Picks any unit vector perpendicular to `axis`, rotates it via `R`,
    and reads the signed angle in the plane perpendicular to `axis`.
    Inputs: `R` of shape `(N, 3, 3)`, `axis` of shape `(3,)`.
    """
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    pf = ref - (ref @ axis) * axis
    pf = pf / np.linalg.norm(pf)
    pt = (R @ pf[:, None])[..., 0]
    sin_a = np.einsum("ij,j->i", np.cross(pf[None, :].repeat(R.shape[0], 0), pt), axis)
    cos_a = pt @ pf
    return np.arctan2(sin_a, cos_a)


def closest_body_order(e1: np.ndarray, e2: np.ndarray, e3: np.ndarray,
                       ) -> tuple[str, np.ndarray] | None:
    """`(order, signs)` of the body-frame Cardan triplet closest to (e1, e2, e3).

    Returns `None` when the three closest body labels collide (axes
    too near a degenerate basis to form a Tait-Bryan triplet).
    """
    labels = []
    signs = np.empty(3)
    body_axes = np.eye(3)
    for i, e in enumerate((e1, e2, e3)):
        dots = body_axes @ e
        j = int(np.argmax(np.abs(dots)))
        labels.append("xyz"[j])
        signs[i] = float(np.sign(dots[j])) or 1.0
    if len(set(labels)) != 3:
        return None
    return "".join(labels), signs
