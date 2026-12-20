"""3D drag/gravity-compensated thrust-tilt conservative polytope & Pontryagin tightening.

Aligned with Section 4.3 (eq:poly_nom_3d, eq:poly_rob_3d) and Appendix B.2
(eq:rho_26, tab:poly_scaling, eq:umax_closed_form).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from src.config import VehicleParams
from src.dynamics.vehicle import E3


def canonical_26_normals() -> Tuple[np.ndarray, float]:
    """Canonical 26-face inscribed thrust polyhedron (Appendix B.2, eq:rho_26).

    Returns:
        normals: (26, 3) unit normal vectors in S^2.
        rho_sph: exact inscribed scaling factor 1 / R_vert,26 ~= 0.8865.
    """
    vecs = []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                v = np.array([ix, iy, iz], dtype=np.float64)
                vecs.append(v / np.linalg.norm(v))
    normals = np.vstack(vecs)
    r_vert = math.sqrt(9.0 - 2.0 * math.sqrt(2.0) - 2.0 * math.sqrt(6.0))
    rho_sph = 1.0 / r_vert
    return normals, rho_sph


def tilt_cone_normals(m_tilt: int, theta_max_rad: float) -> np.ndarray:
    """M_tilt-gon inscribed tilt cone normals m_j (Section 4.3, Appendix B.2)."""
    cos_half = math.cos(math.pi / m_tilt)
    tan_theta = math.tan(theta_max_rad)
    mz = -cos_half * tan_theta
    normals = np.zeros((m_tilt, 3), dtype=np.float64)
    for j in range(m_tilt):
        phi = 2.0 * math.pi * j / m_tilt
        normals[j, 0] = math.cos(phi)
        normals[j, 1] = math.sin(phi)
        normals[j, 2] = mz
    return normals


@dataclass
class ThrustTiltPolytope:
    """Linear half-space representation A u <= b of U_poly^rob(eps_tot,k)."""

    A: np.ndarray               # (M, 3) face normals a_l^T
    b: np.ndarray               # (M,) tightened RHS b_l - eps_tot * ||a_l||_2
    b_nom: np.ndarray           # (M,) untightened nominal RHS b_l
    rho_sph: float
    u_max_bound: float          # Closed-form u_max,k upper bound (eq:umax_closed_form)

    def contains(self, u: np.ndarray, tol: float = 1e-7) -> bool:
        return bool(np.all(self.A @ u <= self.b + tol))

    def is_nonempty(self) -> bool:
        """Fast feasibility check via hover test + OSQP minimum-norm projection."""
        if np.all(self.b >= -1e-9):
            return True
        import osqp
        from scipy import sparse

        prob = osqp.OSQP()
        prob.setup(
            P=sparse.csc_matrix(np.eye(3, dtype=np.float64)),
            q=np.zeros(3, dtype=np.float64),
            A=sparse.csc_matrix(self.A),
            l=np.full(self.A.shape[0], -np.inf, dtype=np.float64),
            u=self.b.astype(np.float64),
            eps_abs=1e-6,
            eps_rel=1e-6,
            max_iter=2000,
            verbose=False,
        )
        res = prob.solve()
        if "solved" in str(res.info.status).lower() and res.x is not None:
            return bool(np.all(self.A @ np.asarray(res.x, dtype=np.float64) <= self.b + 1e-4))
        return False


def build_robust_thrust_polytope(
    params: VehicleParams,
    t_max_minus: float,
    drag_accel_k: np.ndarray,
    delta_d_max: float,
    eps_tot_k: float,
    m_tilt: int = 12,
    g: float = 9.81,
    compensate_drag: bool = True,
) -> ThrustTiltPolytope:
    """Construct Pontryagin-tightened 3D thrust-tilt polytope U_poly^rob (eq:poly_nom_3d, eq:poly_rob_3d)."""
    n_sph, rho_sph = canonical_26_normals()
    m_normals = tilt_cone_normals(m_tilt, params.theta_max_rad)
    a_low = -E3.reshape(1, 3)

    d_k = drag_accel_k if compensate_drag else np.zeros(3, dtype=np.float64)
    dd = delta_d_max if compensate_drag else 0.0
    offset = g * E3 + d_k

    # 1) Thrust sphere faces (unit normals)
    b_sph = rho_sph * (t_max_minus / params.mass) - (n_sph @ offset) - dd

    # 2) Tilt cone faces
    m_norms = np.linalg.norm(m_normals, axis=1)
    b_tilt = -(m_normals @ offset) - m_norms * dd

    # 3) Lower thrust half-space
    b_low = np.array([g + float(np.dot(E3, d_k)) - (params.t_min / params.mass) - dd], dtype=np.float64)

    A = np.vstack([n_sph, m_normals, a_low])
    b_nom = np.concatenate([b_sph, b_tilt, b_low])
    a_norms = np.linalg.norm(A, axis=1)
    b_rob = b_nom - eps_tot_k * a_norms

    # Tight valid upper bound on sup_{u in U_poly^rob} ||u||_2:
    # From thrust-sphere + tilt-cone bounds:
    #   a_T,z in [T_min/m, rho_sph*T_max^-/m], ||a_T,xy|| <= a_T,z * tan(theta_max) <= (T_max^-/m)*sin(theta_max)
    # Hence ||u||_2 <= sqrt( ((T_max^-/m)*sin(theta_max))^2 + max(T_max^-/m - g, g - T_min/m)^2 ) + ||d_k||_2
    t_max_a = max(0.1, (t_max_minus / params.mass) - (dd + eps_tot_k) / rho_sph)
    a_xy_max = t_max_a * math.sin(params.theta_max_rad)
    a_z_max = max(abs(t_max_a - g), abs(g - params.t_min / params.mass))
    u_max_tight = math.hypot(a_xy_max, a_z_max) + float(np.linalg.norm(d_k))
    u_max_loose = (t_max_minus / params.mass) - (dd + eps_tot_k) / rho_sph + float(np.linalg.norm(offset))
    u_max_bound = max(0.5, min(u_max_tight, u_max_loose))

    return ThrustTiltPolytope(
        A=A,
        b=b_rob,
        b_nom=b_nom,
        rho_sph=rho_sph,
        u_max_bound=u_max_bound,
    )
