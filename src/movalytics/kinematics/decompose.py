"""Step 2 (paper §2.2): decompose along calibrated axes.

Single public function: `decompose_custom_axes(R_target, e1, e2, e3)`.
Solves `R_target = R(e3, c₂) · R(e2, c₁) · R(e1, c₀)` for the three
magnitudes (c₀, c₁, c₂) in radians.

Why three calibrated axes instead of a fixed body-frame Euler order:
body-frame Euler constrains each axis to body X, Y, or Z. The
anatomical flexion axis at a joint is not in general aligned with any
body-frame axis (the body model can miss anatomical axes by 5–15°).
With fixed body-frame Euler, the residual axis-misalignment shows up
as cross-DOF bleed-through in the extracted angles. Three arbitrary
calibrated axes per joint let Phase 2 of the calibration absorb the
misalignment as a property of the body model itself.

The implementation is non-iterative and deterministic: no Newton
iteration, no optimisation loop, no branch-dependent convergence.
"""
from __future__ import annotations

import numpy as np

from movalytics.kinematics.rotations import (
    rodrigues,
    signed_angle_about_axis,
    twist_about_axis,
)


def decompose_custom_axes(R_target: np.ndarray,
                          e1: np.ndarray,
                          e2: np.ndarray,
                          e3: np.ndarray) -> np.ndarray:
    """Solve `R_target = R(e3, θ3) · R(e2, θ2) · R(e1, θ1)` for `(θ1, θ2, θ3)`.

    Closed-form via cone intersection. Composition matches
    `scipy.Rotation.as_euler(order)`: axis named *first* is applied
    innermost (rightmost in the matrix product). For axes = (X̂, Ŷ, Ẑ)
    this matches `as_euler("xyz")` to ~1e-9 rad.

    Algorithm:

        v1 := R_target · e1           (= R3·R2·e1 since R1 fixes e1)
        u  := R2 · e1                  (unknown intermediate)
        u·e2 = e1·e2                   (R2 preserves dot with e2)
        u·e3 = v1·e3                   (R3 preserves dot with e3)
        |u| = 1                        (rotation preserves length)
        ⇒ intersect two planes with the unit sphere → 0 / 1 / 2 candidates.
          Pick the candidate whose β-angle is smallest in magnitude
          (the standard biomech "principal branch", β ∈ [−π/2, π/2]).
        β = signed_angle(e1 → u  about e2)
        γ = signed_angle(u  → v1 about e3)
        α = twist(R(e2, −β) · R(e3, −γ) · R_target  about e1)

    Parameters
    ----------
    R_target : (N, 3, 3) — finite SO(3) matrices.
    e1, e2, e3 : (3,) — unit vectors, linearly independent
        (caller enforces this via `JointMapping.__post_init__`).

    Returns
    -------
    (N, 3) angles in radians, ordered (θ1, θ2, θ3) = (α, β, γ).
    """
    n = R_target.shape[0]

    # v1 = R_target @ e1, shape (N, 3)
    v1 = (R_target @ e1[:, None])[..., 0]

    # Constraints on u = R2·e1:  u·e2 = c12 (scalar), u·e3 = c13[i] (per-frame).
    c12 = float(e1 @ e2)
    c13 = v1 @ e3  # (N,)

    # Min-norm solution to A·u = b where A = [e2; e3], b = [c12; c13].
    # u0 = A^T (A A^T)^-1 b. Null space is span(e2 × e3).
    A = np.stack([e2, e3], axis=0)
    AAT_inv = np.linalg.inv(A @ A.T)
    b = np.column_stack([np.full(n, c12), c13])
    u0 = b @ AAT_inv @ A

    d = np.cross(e2, e3)
    d_hat = d / np.linalg.norm(d)

    # |u|² = 1  ⇒  |u0|² + t² = 1   (u0 ⊥ d_hat by construction).
    norm_sq_u0 = np.einsum("ij,ij->i", u0, u0)
    t = np.sqrt(np.maximum(0.0, 1.0 - norm_sq_u0))
    u_pos = u0 + t[:, None] * d_hat
    u_neg = u0 - t[:, None] * d_hat

    # Principal-branch selection: smaller |β|.
    beta_pos = signed_angle_about_axis(np.broadcast_to(e1, (n, 3)), u_pos, e2)
    beta_neg = signed_angle_about_axis(np.broadcast_to(e1, (n, 3)), u_neg, e2)
    use_pos = np.abs(beta_pos) <= np.abs(beta_neg)
    u = np.where(use_pos[:, None], u_pos, u_neg)
    beta = np.where(use_pos, beta_pos, beta_neg)

    gamma = signed_angle_about_axis(u, v1, e3)

    # α from R(e2, −β) · R(e3, −γ) · R_target = R(e1, α).
    R2 = rodrigues(beta, e2)
    R3 = rodrigues(gamma, e3)
    R1 = R2.transpose(0, 2, 1) @ R3.transpose(0, 2, 1) @ R_target
    alpha = twist_about_axis(R1, e1)

    return np.column_stack([alpha, beta, gamma])
