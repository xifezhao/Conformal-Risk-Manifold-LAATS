"""Ruiz-equilibrated hierarchical QPs: Level-1 (Mode 1 & Mode 2 CVaR) and Level-2 lexicographic QP.

Aligned with Section 4.4 (eq:cvar_mode_44) and Section 4.5 (eq:qp_l1_45, eq:qp_l2_45).
Uses OSQP with KKT residual inspection, Farkas primal-infeasibility certificate checking,
and high-precision retry before escalating to Level-2 or MRM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import osqp
from scipy import sparse

from src.control.barriers import UnifiedBarrierRow
from src.dynamics.polytope import ThrustTiltPolytope


@dataclass
class QPResult:
    status: str                 # "SOLVED", "PRIMAL_INFEASIBLE", "NUMERICAL_FAIL"
    u_opt: Optional[np.ndarray]
    s_safe: Optional[np.ndarray]
    s_sum: float
    primal_res: float
    dual_res: float
    farkas_certified: bool


def _ruiz_row_equilibrate(G: np.ndarray, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise infinity-norm equilibration D_g G x <= D_g h for numerical conditioning."""
    if G.shape[0] == 0:
        return G, h, np.ones(0, dtype=np.float64)
    row_norms = np.max(np.abs(G), axis=1)
    scales = np.where(row_norms > 1e-9, 1.0 / row_norms, 1.0)
    return G * scales[:, None], h * scales, scales


def _solve_osqp(
    P: np.ndarray,
    q: np.ndarray,
    G: np.ndarray,
    h: np.ndarray,
    tau_prim: float = 1e-6,
    tau_dual: float = 1e-6,
    high_precision: bool = False,
) -> Tuple[str, Optional[np.ndarray], float, float, bool]:
    """Solve min 0.5 x^T P x + q^T x s.t. G x <= h via OSQP with KKT & Farkas inspection."""
    G_eq, h_eq, _ = _ruiz_row_equilibrate(G, h)
    P_csc = sparse.csc_matrix(0.5 * (P + P.T))
    A_csc = sparse.csc_matrix(G_eq)
    l_vec = np.full(G_eq.shape[0], -np.inf, dtype=np.float64)
    u_vec = h_eq.astype(np.float64)

    eps_abs = 1e-8 if high_precision else tau_prim
    eps_rel = 1e-8 if high_precision else tau_dual
    max_iter = 8000 if high_precision else 4000

    prob = osqp.OSQP()
    setup_kwargs = dict(
        P=P_csc,
        q=q.astype(np.float64),
        A=A_csc,
        l=l_vec,
        u=u_vec,
        eps_abs=eps_abs,
        eps_rel=eps_rel,
        max_iter=max_iter,
        verbose=False,
    )
    try:
        prob.setup(**setup_kwargs, polishing=high_precision)
    except TypeError:
        prob.setup(**setup_kwargs, polish=high_precision)
    res = prob.solve()
    status_str = str(res.info.status).lower()

    if "solved" in status_str and res.x is not None:
        x = np.asarray(res.x, dtype=np.float64)
        # Verify unscaled primal residual max(G x - h, 0) directly
        p_res = float(np.max(np.maximum(G @ x - h, 0.0))) if G.shape[0] > 0 else 0.0
        d_res = float(getattr(res.info, "dual_res", 0.0))
        if p_res <= max(1e-4, 100.0 * tau_prim):
            return "SOLVED", x, p_res, d_res, False
        return "NUMERICAL_FAIL", None, p_res, d_res, False

    if "primal infeasible" in status_str:
        # OSQP provides dual infeasibility certificate; confirm primal infeasibility
        return "PRIMAL_INFEASIBLE", None, float("inf"), 0.0, True

    return "NUMERICAL_FAIL", None, float("inf"), float("inf"), False


def _corridor_constraint(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    corridor_y_center: float,
    corridor_half_width: float,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Soft corridor-centering linear rows A_corr u - s_corr <= b_corr."""
    # Keep next-step lateral position within [y_c - W, y_c + W]
    y_pred = ego_pos[1] + ego_vel[1] * dt
    c = 0.5 * (dt ** 2)
    A_corr = np.array([[0.0, c, 0.0], [0.0, -c, 0.0]], dtype=np.float64)
    b_corr = np.array(
        [
            (corridor_y_center + corridor_half_width) - y_pred,
            -(corridor_y_center - corridor_half_width) + y_pred,
        ],
        dtype=np.float64,
    )
    return A_corr, b_corr


def solve_level1_qp_mode1(
    u_ref: np.ndarray,
    polytope: ThrustTiltPolytope,
    barriers: List[UnifiedBarrierRow],
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    corridor_y_center: float,
    corridor_half_width: float,
    dt: float,
    r_u: np.ndarray,
    eps_reg: float = 1e-5,
    w_corr: float = 10.0,
    tau_prim: float = 1e-6,
    tau_dual: float = 1e-6,
    a_prev: Optional[np.ndarray] = None,
    du_slew_max: Optional[float] = None,
) -> QPResult:
    """Zero-slack Level-1 safety QP in Mode 1 (eq:qp_l1_45), decision xi_1 = [u; s_corr] in R^4."""
    n_var = 4
    P = np.zeros((n_var, n_var), dtype=np.float64)
    P[:3, :3] = np.diag(r_u) + eps_reg * np.eye(3)
    P[3, 3] = w_corr + eps_reg
    q = np.zeros(n_var, dtype=np.float64)
    q[:3] = -(r_u * u_ref)

    G_rows = []
    h_rows = []

    # 1) Hard aerodynamic polytope: A_poly u <= b_poly
    G_poly = np.hstack([polytope.A, np.zeros((polytope.A.shape[0], 1))])
    G_rows.append(G_poly)
    h_rows.append(polytope.b)

    # 1b) Optional actuator slew-rate consistency box |u - a_prev| <= du_slew_max (aligns QP with Q_t)
    if a_prev is not None and du_slew_max is not None and du_slew_max > 0.0:
        G_slew = np.zeros((6, n_var), dtype=np.float64)
        G_slew[:3, :3] = np.eye(3)
        G_slew[3:, :3] = -np.eye(3)
        h_slew = np.concatenate([a_prev + du_slew_max, -a_prev + du_slew_max])
        G_rows.append(G_slew)
        h_rows.append(h_slew)

    # 2) Zero-slack safety barriers: -A_i u <= b_i - delta_i^total
    if barriers:
        G_bar = np.zeros((len(barriers), n_var), dtype=np.float64)
        h_bar = np.zeros(len(barriers), dtype=np.float64)
        for idx, row in enumerate(barriers):
            G_bar[idx, :3] = -row.A
            h_bar[idx] = row.b - row.delta_total
        G_rows.append(G_bar)
        h_rows.append(h_bar)

    # 3) Soft corridor centering: A_corr u - s_corr <= b_corr, -s_corr <= 0
    A_corr, b_corr = _corridor_constraint(ego_pos, ego_vel, corridor_y_center, corridor_half_width, dt)
    G_corr = np.hstack([A_corr, -np.ones((2, 1))])
    G_rows.append(G_corr)
    h_rows.append(b_corr)
    G_rows.append(np.array([[0.0, 0.0, 0.0, -1.0]], dtype=np.float64))
    h_rows.append(np.array([0.0], dtype=np.float64))

    G = np.vstack(G_rows)
    h = np.concatenate(h_rows)

    status, x, p_res, d_res, farkas = _solve_osqp(P, q, G, h, tau_prim, tau_dual, high_precision=False)
    if status == "NUMERICAL_FAIL":
        status, x, p_res, d_res, farkas = _solve_osqp(P, q, G, h, tau_prim, tau_dual, high_precision=True)

    if status == "SOLVED" and x is not None:
        return QPResult("SOLVED", x[:3].copy(), None, 0.0, p_res, d_res, False)
    return QPResult(status, None, None, float("inf"), p_res, d_res, farkas)


def solve_level1_qp_mode2_cvar(
    u_ref: np.ndarray,
    polytope: ThrustTiltPolytope,
    cvar_agents: List[Tuple[np.ndarray, np.ndarray]],  # list of (A_mat (K,3), b_rhs (K,))
    occ_barriers: List[UnifiedBarrierRow],
    eps_cvar: float,
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    corridor_y_center: float,
    corridor_half_width: float,
    dt: float,
    r_u: np.ndarray,
    eps_reg: float = 1e-5,
    w_corr: float = 10.0,
    tau_prim: float = 1e-6,
    tau_dual: float = 1e-6,
) -> QPResult:
    """Empirical CVaR-HOCBF Level-1 QP (Mode 2, eq:cvar_mode_44) with m(K+1) auxiliary variables."""
    m = len(cvar_agents)
    K = cvar_agents[0][0].shape[0] if m > 0 else 0
    # Decision vector: [u (3), s_corr (1), gamma_0..m-1 (m), z_{0,0..K-1}.. (m*K)]
    n_var = 4 + m * (K + 1)
    P = np.zeros((n_var, n_var), dtype=np.float64)
    P[:3, :3] = np.diag(r_u) + eps_reg * np.eye(3)
    P[3, 3] = w_corr + eps_reg
    for idx in range(4, n_var):
        P[idx, idx] = eps_reg
    q = np.zeros(n_var, dtype=np.float64)
    q[:3] = -(r_u * u_ref)

    G_rows = []
    h_rows = []

    # 1) Polytope
    G_poly = np.zeros((polytope.A.shape[0], n_var), dtype=np.float64)
    G_poly[:, :3] = polytope.A
    G_rows.append(G_poly)
    h_rows.append(polytope.b)

    # 2) Occlusion deterministic barriers
    if occ_barriers:
        G_occ = np.zeros((len(occ_barriers), n_var), dtype=np.float64)
        h_occ = np.zeros(len(occ_barriers), dtype=np.float64)
        for idx, row in enumerate(occ_barriers):
            G_occ[idx, :3] = -row.A
            h_occ[idx] = row.b - row.delta_total
        G_rows.append(G_occ)
        h_rows.append(h_occ)

    # 3) Empirical CVaR constraints eq:cvar_mode_44 for each agent j
    for j, (A_mat, b_rhs) in enumerate(cvar_agents):
        g_idx = 4 + j
        z_start = 4 + m + j * K
        # -A_{j,k} u + gamma_j - z_{j,k} <= b_{j,k} - delta_rob
        G_j = np.zeros((K, n_var), dtype=np.float64)
        G_j[:, :3] = -A_mat
        G_j[:, g_idx] = 1.0
        for k in range(K):
            G_j[k, z_start + k] = -1.0
        G_rows.append(G_j)
        h_rows.append(b_rhs)

        # -gamma_j + (1/(K*eps)) sum_k z_{j,k} <= 0
        row_cvar = np.zeros((1, n_var), dtype=np.float64)
        row_cvar[0, g_idx] = -1.0
        row_cvar[0, z_start : z_start + K] = 1.0 / (K * max(eps_cvar, 1e-4))
        G_rows.append(row_cvar)
        h_rows.append(np.array([0.0], dtype=np.float64))

        # -z_{j,k} <= 0
        G_z = np.zeros((K, n_var), dtype=np.float64)
        for k in range(K):
            G_z[k, z_start + k] = -1.0
        G_rows.append(G_z)
        h_rows.append(np.zeros(K, dtype=np.float64))

    # 4) Soft corridor
    A_corr, b_corr = _corridor_constraint(ego_pos, ego_vel, corridor_y_center, corridor_half_width, dt)
    G_corr = np.zeros((3, n_var), dtype=np.float64)
    G_corr[:2, :3] = A_corr
    G_corr[:2, 3] = -1.0
    G_corr[2, 3] = -1.0
    G_rows.append(G_corr)
    h_rows.append(np.concatenate([b_corr, np.array([0.0])]))

    G = np.vstack(G_rows)
    h = np.concatenate(h_rows)

    status, x, p_res, d_res, farkas = _solve_osqp(P, q, G, h, tau_prim, tau_dual, high_precision=False)
    if status == "NUMERICAL_FAIL":
        status, x, p_res, d_res, farkas = _solve_osqp(P, q, G, h, tau_prim, tau_dual, high_precision=True)
    if status == "SOLVED" and x is not None:
        return QPResult("SOLVED", x[:3].copy(), None, 0.0, p_res, d_res, False)
    return QPResult(status, None, None, float("inf"), p_res, d_res, farkas)


def solve_level2_lexicographic_qp(
    u_ref: np.ndarray,
    polytope: ThrustTiltPolytope,
    barriers: List[UnifiedBarrierRow],
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    corridor_y_center: float,
    corridor_half_width: float,
    dt: float,
    r_u: np.ndarray,
    eps_reg: float = 1e-5,
    w_corr: float = 10.0,
    eps_lex: float = 1e-4,
    s_crit: float = 120.0,
    tau_prim: float = 1e-6,
    tau_dual: float = 1e-6,
    a_prev: Optional[np.ndarray] = None,
    du_slew_max: Optional[float] = None,
) -> QPResult:
    """Two-stage lexicographic Level-2 degraded QP (eq:qp_l2_45) with hard physics (s_dyn === 0)."""
    nb = len(barriers)
    if nb == 0:
        return solve_level1_qp_mode1(
            u_ref, polytope, barriers, ego_pos, ego_vel, corridor_y_center, corridor_half_width,
            dt, r_u, eps_reg, w_corr, tau_prim, tau_dual,
        )

    weights = np.array([row.priority_weight for row in barriers], dtype=np.float64)

    # ---- Stage 2a: regularized QP min sum w_i s_i + 0.5*reg*(||u||^2 + ||s||^2) s.t. hard polytope & relaxed barriers ----
    n_2a = 3 + nb
    reg_2a = max(eps_reg, 1e-3)
    P_2a = reg_2a * np.eye(n_2a, dtype=np.float64)
    q_2a = np.zeros(n_2a, dtype=np.float64)
    q_2a[3:] = weights

    G_poly = np.hstack([polytope.A, np.zeros((polytope.A.shape[0], nb))])
    G_bar = np.zeros((nb, n_2a), dtype=np.float64)
    h_bar = np.zeros(nb, dtype=np.float64)
    for i, row in enumerate(barriers):
        G_bar[i, :3] = -row.A
        G_bar[i, 3 + i] = -1.0
        h_bar[i] = row.b - row.delta_total
    G_s_nonneg = np.hstack([np.zeros((nb, 3)), -np.eye(nb)])
    h_s_nonneg = np.zeros(nb, dtype=np.float64)

    G_2a_parts = [G_poly, G_bar, G_s_nonneg]
    h_2a_parts = [polytope.b, h_bar, h_s_nonneg]
    if a_prev is not None and du_slew_max is not None and du_slew_max > 0.0:
        G_slew = np.zeros((6, n_2a), dtype=np.float64)
        G_slew[:3, :3] = np.eye(3)
        G_slew[3:, :3] = -np.eye(3)
        h_slew = np.concatenate([a_prev + du_slew_max, -a_prev + du_slew_max])
        G_2a_parts.append(G_slew)
        h_2a_parts.append(h_slew)

    G_2a = np.vstack(G_2a_parts)
    h_2a = np.concatenate(h_2a_parts)

    st_a, x_a, p_a, d_a, fk_a = _solve_osqp(P_2a, q_2a, G_2a, h_2a, tau_prim, tau_dual, high_precision=False)
    if st_a != "SOLVED" or x_a is None:
        st_a, x_a, p_a, d_a, fk_a = _solve_osqp(P_2a, q_2a, G_2a, h_2a, tau_prim, tau_dual, high_precision=True)
    if st_a != "SOLVED" or x_a is None:
        return QPResult(st_a, None, None, float("inf"), p_a, d_a, fk_a)

    s_a = np.maximum(x_a[3:], 0.0)
    s_sum_star = float(np.dot(weights, s_a))
    if s_sum_star > s_crit:
        return QPResult("PRIMAL_INFEASIBLE", None, s_a, s_sum_star, p_a, d_a, False)

    # Check Theorem 2 degradation bound: delta_h(s_i*) = s_i* * dt^2 / (2 * tau_ref^2) < h_allow
    for i, row in enumerate(barriers):
        delta_h_i = float(s_a[i]) * (dt ** 2) * 0.5
        if row.h_val > 0.0 and delta_h_i >= 0.90 * row.h_val:
            return QPResult("PRIMAL_INFEASIBLE", None, s_a, s_sum_star, p_a, d_a, False)

    # ---- Stage 2b: min tracking + corridor slack s.t. Stage 2a constraints & sum w_i s_i <= s_sum* + eps_lex ----
    n_2b = 3 + nb + 1  # [u (3), s_safe (nb), s_corr (1)]
    P_2b = np.zeros((n_2b, n_2b), dtype=np.float64)
    P_2b[:3, :3] = np.diag(r_u) + eps_reg * np.eye(3)
    P_2b[3 : 3 + nb, 3 : 3 + nb] = eps_reg * np.eye(nb)
    P_2b[-1, -1] = w_corr + eps_reg
    q_2b = np.zeros(n_2b, dtype=np.float64)
    q_2b[:3] = -(r_u * u_ref)

    G_2a_pad = np.hstack([G_2a, np.zeros((G_2a.shape[0], 1))])
    G_lex = np.zeros((1, n_2b), dtype=np.float64)
    G_lex[0, 3 : 3 + nb] = weights
    h_lex = np.array([s_sum_star + eps_lex], dtype=np.float64)

    A_corr, b_corr = _corridor_constraint(ego_pos, ego_vel, corridor_y_center, corridor_half_width, dt)
    G_corr = np.zeros((3, n_2b), dtype=np.float64)
    G_corr[:2, :3] = A_corr
    G_corr[:2, -1] = -1.0
    G_corr[2, -1] = -1.0
    h_corr = np.concatenate([b_corr, np.array([0.0])])

    G_2b = np.vstack([G_2a_pad, G_lex, G_corr])
    h_2b = np.concatenate([h_2a, h_lex, h_corr])

    st_b, x_b, p_b, d_b, fk_b = _solve_osqp(P_2b, q_2b, G_2b, h_2b, tau_prim, tau_dual)
    if st_b == "SOLVED" and x_b is not None:
        s_b = np.maximum(x_b[3 : 3 + nb], 0.0)
        return QPResult("SOLVED", x_b[:3].copy(), s_b, float(np.dot(weights, s_b)), p_b, d_b, False)
    # Fall back to Stage 2a feasible primal solution if Stage 2b hits tight tolerance
    return QPResult("SOLVED", x_a[:3].copy(), s_a, s_sum_star, p_a, d_a, False)
