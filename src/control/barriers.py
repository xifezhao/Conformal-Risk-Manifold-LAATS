"""Unified 3D downwash HOCBFs, conformal margin Delta_conf, and fixed-center occlusion barriers.

Aligned with Section 4.4 (eq:hocbf_3d, eq:compat_44, eq:delta_conf_44,
eq:delta_model_44, eq:occ_barriers_44, eq:split_num_44, eq:unified_qp_row_44).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.sim.geometry import OcclusionSphere


@dataclass
class UnifiedBarrierRow:
    """Single affine HOCBF inequality: A u + b >= delta_total."""

    name: str
    is_occlusion: bool
    is_intruder: bool
    A: np.ndarray           # (3,)
    b: float
    delta_total: float
    h_val: float            # current normalized barrier h_bar(t_k)
    h_dot: float            # current derivative h_bar_dot(t_k)
    alpha1: float
    alpha2: float
    alpha1_compat: float    # worst-case initial compatibility (eq:compat_44)
    priority_weight: float  # w_{s,i} for Level-2 lexicographic QP


def compute_alpha1_compat(h_val: float, h_dot: float, alpha_min: float) -> float:
    """Exact piecewise compatibility lower bound eq:compat_44."""
    if h_val > 1e-9:
        return max(alpha_min, max(0.0, -h_dot) / h_val)
    if abs(h_val) <= 1e-9 and h_dot >= -1e-9:
        return alpha_min
    return float("inf")


def build_visible_barrier_row(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    obs_pos_hat: np.ndarray,
    obs_vel_hat: np.ndarray,
    obs_acc_hat: np.ndarray,
    d_xy: float,
    d_z: float,
    radii_pva: Tuple[float, float, float],
    u_max_k: float,
    eps_tot_k: float,
    dt: float,
    tau_ref: float = 1.0,
    alpha1_default: float = 1.5,
    alpha2_default: float = 2.0,
    alpha_min: float = 0.5,
    alpha_max: float = 4.0,
    l_zoh_uniform: float = 0.35,
    delta_num_cbc: float = 0.0,
    use_conformal_margin: bool = True,
    use_model_margin: bool = True,
    use_zoh_margin: bool = True,
    is_intruder: bool = False,
    name: str = "agent",
) -> UnifiedBarrierRow:
    """Construct unified Mode 1 affine HOCBF row (eq:hocbf_3d, eq:delta_conf_44, eq:delta_model_44)."""
    q_diag = np.array([1.0 / (d_xy ** 2), 1.0 / (d_xy ** 2), 1.0 / (d_z ** 2)], dtype=np.float64)
    lam_max_q = 1.0 / (min(d_xy, d_z) ** 2)

    dp = ego_pos - obs_pos_hat
    dv = ego_vel - obs_vel_hat
    q_dp = q_diag * dp
    q_dv = q_diag * dv

    h_val = float(np.dot(dp, q_dp) - 1.0)
    h_dot = float(2.0 * np.dot(dp, q_dv))

    rp, rv, ra = radii_pva
    # Conservative worst-case initial compatibility over calibrated tube (eq:compat_44)
    if use_conformal_margin and rp > 0.0:
        h_wc = h_val - 2.0 * float(np.linalg.norm(q_dp)) * rp
        h_dot_wc = h_dot - 2.0 * (
            float(np.linalg.norm(q_dv)) * rp + float(np.linalg.norm(q_dp)) * rv + lam_max_q * rp * rv
        )
    else:
        h_wc, h_dot_wc = h_val, h_dot

    alpha1_compat = compute_alpha1_compat(h_wc, h_dot_wc, alpha_min)
    alpha1 = min(alpha_max, max(alpha1_default, 1.5 * alpha1_compat)) if np.isfinite(alpha1_compat) else alpha_max
    alpha2 = alpha2_default
    c_alpha = alpha1 + alpha2
    d_alpha = alpha1 * alpha2

    # Nominal affine HOCBF coefficients eq:hocbf_3d
    t2 = tau_ref ** 2
    A_vec = 2.0 * t2 * q_dp
    b_val = t2 * (
        2.0 * float(np.dot(dv, q_dv))
        - 2.0 * float(np.dot(q_dp, obs_acc_hat))
        + c_alpha * h_dot
        + d_alpha * h_val
    )

    # Closed-form conformal robust margin Delta_conf,j,0 (eq:delta_conf_44)
    if use_conformal_margin:
        n_q_dp = float(np.linalg.norm(q_dp))
        n_q_dv = float(np.linalg.norm(q_dv))
        n_a_hat = float(np.linalg.norm(obs_acc_hat))
        delta_conf = 2.0 * t2 * (
            (lam_max_q * (u_max_k + n_a_hat) + c_alpha * n_q_dv + d_alpha * n_q_dp) * rp
            + (2.0 * n_q_dv + c_alpha * n_q_dp) * rv
            + n_q_dp * ra
            + lam_max_q * (rp * ra + c_alpha * rp * rv)
        )
    else:
        delta_conf = 0.0

    # Uniform model-error margin delta_model (eq:delta_model_44)
    if use_model_margin:
        delta_model = 2.0 * t2 * (float(np.linalg.norm(q_dp)) + lam_max_q * (rp if use_conformal_margin else 0.0)) * eps_tot_k
    else:
        delta_model = 0.0

    delta_zoh = l_zoh_uniform * dt if use_zoh_margin else 0.0
    delta_total = delta_model + delta_conf + delta_zoh + delta_num_cbc

    return UnifiedBarrierRow(
        name=name,
        is_occlusion=False,
        is_intruder=is_intruder,
        A=A_vec,
        b=float(b_val),
        delta_total=float(delta_total),
        h_val=h_val,
        h_dot=h_dot,
        alpha1=alpha1,
        alpha2=alpha2,
        alpha1_compat=alpha1_compat,
        priority_weight=3.0 if is_intruder else 1.0,
    )


def build_occlusion_barrier_row(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    sphere: OcclusionSphere,
    eps_tot_k: float,
    dt: float,
    tau_ref: float = 1.0,
    alpha1_default: float = 1.5,
    alpha2_default: float = 2.0,
    alpha_min: float = 0.5,
    alpha_max: float = 4.0,
    l_zoh_uniform: float = 0.35,
    delta_num_cbc: float = 0.0,
    name: str = "occ",
) -> UnifiedBarrierRow:
    """Fixed-center expanding 3D occlusion sphere barrier row (eq:occ_barriers_44)."""
    d_q = ego_pos - sphere.center
    r_q = sphere.r_eff
    r_ref = sphere.r_eff
    r_dot = sphere.v_expand
    inv_rref2 = 1.0 / (r_ref ** 2)

    d_norm2 = float(np.dot(d_q, d_q))
    h_val = (d_norm2 - r_q ** 2) * inv_rref2
    h_dot = 2.0 * (float(np.dot(d_q, ego_vel)) - r_q * r_dot) * inv_rref2

    alpha1_compat = compute_alpha1_compat(h_val, h_dot, alpha_min)
    alpha1 = min(alpha_max, max(alpha1_default, alpha1_compat)) if np.isfinite(alpha1_compat) else alpha_max
    alpha2 = alpha2_default
    c_alpha = alpha1 + alpha2
    d_alpha = alpha1 * alpha2

    t2 = tau_ref ** 2
    A_vec = (2.0 * t2 * inv_rref2) * d_q
    b_val = (t2 * inv_rref2) * (
        2.0 * float(np.dot(ego_vel, ego_vel))
        - 2.0 * (r_dot ** 2)
        + 2.0 * c_alpha * (float(np.dot(d_q, ego_vel)) - r_q * r_dot)
        + d_alpha * (d_norm2 - r_q ** 2)
    )

    delta_model = float(np.linalg.norm(A_vec)) * eps_tot_k
    delta_zoh = l_zoh_uniform * dt
    delta_total = delta_model + delta_zoh + delta_num_cbc

    return UnifiedBarrierRow(
        name=name,
        is_occlusion=True,
        is_intruder=True,
        A=A_vec,
        b=float(b_val),
        delta_total=float(delta_total),
        h_val=h_val,
        h_dot=h_dot,
        alpha1=alpha1,
        alpha2=alpha2,
        alpha1_compat=alpha1_compat,
        priority_weight=4.0,  # highest priority for blind-zone occlusion primitives
    )


def evaluate_cvar_rollout_coeffs(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    rollouts_j: np.ndarray,  # (K, H_p+1, 9) for agent j
    d_xy: float,
    d_z: float,
    eps_tot_k: float,
    dt: float,
    tau_ref: float = 1.0,
    alpha1: float = 1.5,
    alpha2: float = 2.0,
    l_zoh_uniform: float = 0.35,
    delta_num_cbc: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-rollout (A_{j,k}, b_{j,k} - delta_rob) for Mode 2 CVaR-HOCBF (eq:cvar_mode_44)."""
    K = rollouts_j.shape[0]
    q_diag = np.array([1.0 / (d_xy ** 2), 1.0 / (d_xy ** 2), 1.0 / (d_z ** 2)], dtype=np.float64)
    c_alpha = alpha1 + alpha2
    d_alpha = alpha1 * alpha2
    t2 = tau_ref ** 2

    A_mat = np.zeros((K, 3), dtype=np.float64)
    b_rhs = np.zeros(K, dtype=np.float64)
    for k in range(K):
        p_o = rollouts_j[k, 0, 0:3]
        v_o = rollouts_j[k, 0, 3:6]
        a_o = rollouts_j[k, 0, 6:9]
        dp = ego_pos - p_o
        dv = ego_vel - v_o
        q_dp = q_diag * dp
        q_dv = q_diag * dv
        h_val = float(np.dot(dp, q_dp) - 1.0)
        h_dot = float(2.0 * np.dot(dp, q_dv))
        A_k = 2.0 * t2 * q_dp
        b_k = t2 * (
            2.0 * float(np.dot(dv, q_dv))
            - 2.0 * float(np.dot(q_dp, a_o))
            + c_alpha * h_dot
            + d_alpha * h_val
        )
        delta_model = float(np.linalg.norm(A_k)) * eps_tot_k
        delta_rob = delta_model + l_zoh_uniform * dt + delta_num_cbc
        A_mat[k] = A_k
        b_rhs[k] = b_k - delta_rob
    return A_mat, b_rhs
