"""Unit tests verifying mathematical invariants against main.tex formulas."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.conformal.split_conformal import InterpolationRemainders, exact_order_statistic
from src.control.barriers import build_occlusion_barrier_row, build_visible_barrier_row
from src.control.qp_solver import solve_level1_qp_mode1, solve_level2_lexicographic_qp
from src.dynamics.polytope import build_robust_thrust_polytope, canonical_26_normals
from src.dynamics.vehicle import ActuatorCommand, E3, compute_drag_accel, rk4_step_nominal
from src.sim.geometry import OcclusionSphere


def test_polytope_26_scaling_and_feasibility() -> None:
    normals, rho = canonical_26_normals()
    assert normals.shape == (26, 3)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-12)
    # Appendix B.2 eq:rho_26: rho_sph,26 ~= 0.8865
    assert abs(rho - 0.8865) < 5e-4

    cfg = load_config(smoke=True, base_dir=ROOT)
    poly = build_robust_thrust_polytope(
        params=cfg.uav,
        t_max_minus=cfg.uav.t_max * 0.96,
        drag_accel_k=np.array([0.2, 0.0, 0.0]),
        delta_d_max=0.05,
        eps_tot_k=0.8,
        m_tilt=12,
    )
    assert poly.A.shape == (26 + 12 + 1, 3)
    assert poly.is_nonempty()
    assert poly.contains(np.zeros(3))


def test_conformal_order_statistic_and_remainders() -> None:
    rem = InterpolationRemainders.from_params(dt=0.05, a_err_max=4.0, j_err_max=6.0)
    assert math.isclose(rem.delta_p, 0.125 * 0.0025 * 4.0, rel_tol=1e-9)
    assert math.isclose(rem.delta_v, 0.125 * 0.0025 * 6.0, rel_tol=1e-9)
    assert math.isclose(rem.delta_a, 0.5 * 0.05 * 6.0, rel_tol=1e-9)

    scores = [float(i) for i in range(1, 101)]
    # k = ceil(101 * 0.95) = ceil(95.95) = 96 -> score 96.0
    assert exact_order_statistic(scores, 0.05) == 96.0
    assert math.isinf(exact_order_statistic([1.0, 2.0], 0.05))


def test_visible_and_occlusion_barriers_and_qp() -> None:
    cfg = load_config(smoke=True, base_dir=ROOT)
    poly = build_robust_thrust_polytope(
        params=cfg.uav,
        t_max_minus=cfg.uav.t_max * 0.96,
        drag_accel_k=np.zeros(3),
        delta_d_max=0.05,
        eps_tot_k=0.5,
    )
    row_vis = build_visible_barrier_row(
        ego_pos=np.array([0.0, 0.0, 30.0]),
        ego_vel=np.array([8.0, 0.0, 0.0]),
        obs_pos_hat=np.array([22.0, 4.0, 30.0]),
        obs_vel_hat=np.array([-2.0, 0.0, 0.0]),
        obs_acc_hat=np.zeros(3),
        d_xy=4.0,
        d_z=8.0,
        radii_pva=(0.25, 0.3, 0.4),
        u_max_k=poly.u_max_bound,
        eps_tot_k=0.5,
        dt=0.05,
    )
    assert row_vis.h_val > 0.0
    assert row_vis.delta_total > 0.0

    sph = OcclusionSphere(center=np.array([32.0, 8.0, 30.0]), r_0=2.5, r_eff=4.2, v_expand=15.0)
    row_occ = build_occlusion_barrier_row(
        ego_pos=np.array([0.0, 0.0, 30.0]),
        ego_vel=np.array([8.0, 0.0, 0.0]),
        sphere=sph,
        eps_tot_k=0.5,
        dt=0.05,
    )
    assert row_occ.h_val > 0.0

    res1 = solve_level1_qp_mode1(
        u_ref=np.array([1.0, 0.0, 0.0]),
        polytope=poly,
        barriers=[row_vis, row_occ],
        ego_pos=np.array([0.0, 0.0, 30.0]),
        ego_vel=np.array([10.0, 0.0, 0.0]),
        corridor_y_center=0.0,
        corridor_half_width=14.0,
        dt=0.05,
        r_u=np.ones(3),
    )
    assert res1.status == "SOLVED" and res1.u_opt is not None
    assert poly.contains(res1.u_opt, tol=1e-4)

    res2 = solve_level2_lexicographic_qp(
        u_ref=np.array([1.0, 0.0, 0.0]),
        polytope=poly,
        barriers=[row_vis, row_occ],
        ego_pos=np.array([0.0, 0.0, 30.0]),
        ego_vel=np.array([10.0, 0.0, 0.0]),
        corridor_y_center=0.0,
        corridor_half_width=14.0,
        dt=0.05,
        r_u=np.ones(3),
    )
    assert res2.status == "SOLVED" and res2.u_opt is not None


def test_rk4_hover_invariance() -> None:
    cfg = load_config(smoke=True, base_dir=ROOT)
    cmd = ActuatorCommand(thrust=cfg.uav.mass * 9.81, z_b=E3.copy())
    p, v, sub = rk4_step_nominal(
        np.array([10.0, 0.0, 30.0]),
        np.zeros(3),
        cmd,
        0.0,
        0.05,
        4,
        cfg.uav,
        wind_nom_fn=lambda pos, t: np.zeros(3),
    )
    assert np.allclose(p, [10.0, 0.0, 30.0], atol=1e-10)
    assert np.allclose(v, [0.0, 0.0, 0.0], atol=1e-10)
    assert sub.shape == (5, 3)


if __name__ == "__main__":
    test_polytope_26_scaling_and_feasibility()
    test_conformal_order_statistic_and_remainders()
    test_visible_and_occlusion_barriers_and_qp()
    test_rk4_hover_invariance()
    print("All core unit tests PASSED.")
