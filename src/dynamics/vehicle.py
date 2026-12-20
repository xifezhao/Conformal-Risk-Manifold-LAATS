"""3D differential-flatness aerial vehicle dynamics, drag, RK4, and domain checks.

Aligned with Section 3.2--3.3 (eq:3d_dyn, eq:actuator_set, eq:err_decomp_3d,
eq:compact_domain_3d, eq:domain_margin_3d) and Appendix C (tab:veh_params).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np

from src.config import VehicleParams

E3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)


@dataclass
class ActuatorCommand:
    thrust: float           # Net rotor thrust T_t (N)
    z_b: np.ndarray         # Unit body thrust axis z_{B,t} in S^2

    def normalized(self) -> "ActuatorCommand":
        nrm = float(np.linalg.norm(self.z_b))
        z = self.z_b / max(nrm, 1e-12)
        return ActuatorCommand(thrust=float(self.thrust), z_b=z)


@dataclass
class VehicleState:
    pos: np.ndarray         # p_e in R^3 (ENU, m)
    vel: np.ndarray         # v_e in R^3 (m/s)
    acc: np.ndarray         # a_actual in R^3 (m/s^2)
    cmd: ActuatorCommand    # last realized actuator command q_{t-1}

    def copy(self) -> "VehicleState":
        return VehicleState(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            acc=self.acc.copy(),
            cmd=ActuatorCommand(self.cmd.thrust, self.cmd.z_b.copy()),
        )


def compute_drag_force(v_air: np.ndarray, params: VehicleParams) -> np.ndarray:
    """F_drag(v_a) = D_1 v_a + D_2 ||v_a||_2 v_a (Section 3.2)."""
    speed = float(np.linalg.norm(v_air))
    return params.d1_vec * v_air + params.d2_vec * speed * v_air


def compute_drag_accel(v_air: np.ndarray, params: VehicleParams) -> np.ndarray:
    """d = (1/m) F_drag(v_a)."""
    return compute_drag_force(v_air, params) / params.mass


def nominal_acceleration(
    pos: np.ndarray,
    vel: np.ndarray,
    cmd: ActuatorCommand,
    t: float,
    params: VehicleParams,
    wind_nom_fn: Callable[[np.ndarray, float], np.ndarray],
    g: float = 9.81,
) -> np.ndarray:
    """a_nom(x_t, q_t^*) = (T/m) z_B - g e_3 - (1/m) F_drag(v - w_hat(p, t))."""
    w_hat = wind_nom_fn(pos, t)
    v_air = vel - w_hat
    return (cmd.thrust / params.mass) * cmd.z_b - g * E3 - compute_drag_accel(v_air, params)


def actual_acceleration(
    pos: np.ndarray,
    vel: np.ndarray,
    cmd: ActuatorCommand,
    t: float,
    params: VehicleParams,
    wind_true_fn: Callable[[np.ndarray, float], np.ndarray],
    gust_accel_fn: Callable[[np.ndarray, float], np.ndarray],
    g: float = 9.81,
) -> np.ndarray:
    """Exact 3D translational dynamics eq:3d_dyn."""
    w_true = wind_true_fn(pos, t)
    v_air = vel - w_true
    e_wind = gust_accel_fn(pos, t)
    return (cmd.thrust / params.mass) * cmd.z_b - g * E3 - compute_drag_accel(v_air, params) + e_wind


def rk4_step_nominal(
    pos: np.ndarray,
    vel: np.ndarray,
    cmd: ActuatorCommand,
    t0: float,
    dt: float,
    substeps: int,
    params: VehicleParams,
    wind_nom_fn: Callable[[np.ndarray, float], np.ndarray],
    g: float = 9.81,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """S-substep RK4 nominal rollout F_RK4(x_k, q_t^*) re-evaluating w_hat at each stage."""
    h = dt / substeps
    p = pos.astype(np.float64).copy()
    v = vel.astype(np.float64).copy()
    t = t0
    sub_positions = np.zeros((substeps + 1, 3), dtype=np.float64)
    sub_positions[0] = p
    for s in range(substeps):
        k1_p = v
        k1_v = nominal_acceleration(p, v, cmd, t, params, wind_nom_fn, g)

        k2_p = v + 0.5 * h * k1_v
        k2_v = nominal_acceleration(p + 0.5 * h * k1_p, k2_p, cmd, t + 0.5 * h, params, wind_nom_fn, g)

        k3_p = v + 0.5 * h * k2_v
        k3_v = nominal_acceleration(p + 0.5 * h * k2_p, k3_p, cmd, t + 0.5 * h, params, wind_nom_fn, g)

        k4_p = v + h * k3_v
        k4_v = nominal_acceleration(p + h * k3_p, k4_p, cmd, t + h, params, wind_nom_fn, g)

        p = p + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v = v + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        t += h
        sub_positions[s + 1] = p
    return p, v, sub_positions


def rk4_step_actual(
    pos: np.ndarray,
    vel: np.ndarray,
    cmd: ActuatorCommand,
    t0: float,
    dt: float,
    substeps: int,
    params: VehicleParams,
    wind_true_fn: Callable[[np.ndarray, float], np.ndarray],
    gust_accel_fn: Callable[[np.ndarray, float], np.ndarray],
    g: float = 9.81,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """S-substep RK4 ground-truth plant propagation under ZOH command q_t^*."""
    h = dt / substeps
    p = pos.astype(np.float64).copy()
    v = vel.astype(np.float64).copy()
    t = t0
    for _ in range(substeps):
        k1_p = v
        k1_v = actual_acceleration(p, v, cmd, t, params, wind_true_fn, gust_accel_fn, g)

        k2_p = v + 0.5 * h * k1_v
        k2_v = actual_acceleration(p + 0.5 * h * k1_p, k2_p, cmd, t + 0.5 * h, params, wind_true_fn, gust_accel_fn, g)

        k3_p = v + 0.5 * h * k2_v
        k3_v = actual_acceleration(p + 0.5 * h * k2_p, k3_p, cmd, t + 0.5 * h, params, wind_true_fn, gust_accel_fn, g)

        k4_p = v + h * k3_v
        k4_v = actual_acceleration(p + h * k3_p, k4_p, cmd, t + h, params, wind_true_fn, gust_accel_fn, g)

        p = p + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v = v + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        t += h
    a_end = actual_acceleration(p, v, cmd, t, params, wind_true_fn, gust_accel_fn, g)
    return p, v, a_end


def check_compact_domain(
    pos: np.ndarray,
    vel: np.ndarray,
    airspace_bounds: Dict[str, float],
    params: VehicleParams,
    margin_pos: float = 0.0,
    margin_vel: float = 0.0,
) -> bool:
    """Verify membership in compact operational domain K_t (eq:compact_domain_3d)."""
    in_x = (airspace_bounds["xmin"] + margin_pos) <= pos[0] <= (airspace_bounds["xmax"] - margin_pos)
    in_y = (airspace_bounds["ymin"] + margin_pos) <= pos[1] <= (airspace_bounds["ymax"] - margin_pos)
    in_z = (airspace_bounds["zmin"] + margin_pos) <= pos[2] <= (airspace_bounds["zmax"] - margin_pos)
    v_xy = float(np.linalg.norm(vel[:2]))
    in_vxy = v_xy <= (params.v_xy_max - margin_vel)
    in_vz = (params.v_z_min + margin_vel) <= vel[2] <= (params.v_z_max - margin_vel)
    return bool(in_x and in_y and in_z and in_vxy and in_vz)


def estimate_intra_step_drag_variation(
    v_air_k: np.ndarray,
    params: VehicleParams,
    dt: float,
    a_bar: float,
) -> float:
    """Conservative upper bound Delta d_max on ||d(t) - d(t_k)||_2 over [t_k, t_{k+1}]."""
    dv_max = a_bar * dt
    speed = float(np.linalg.norm(v_air_k))
    # Jacobian norm bound for D1 v + D2 ||v|| v is <= max(D1) + 2*max(D2)*(||v|| + dv_max)
    lip_drag = (float(np.max(params.d1_vec)) + 2.0 * float(np.max(params.d2_vec)) * (speed + dv_max)) / params.mass
    return lip_drag * dv_max


def max_drag_accel_over_domain(params: VehicleParams, max_wind_speed: float = 12.0) -> float:
    """Upper bound on (1/m)||F_drag(v_a)||_2 over K_t for eq:a_bar_3d."""
    v_max_3d = float(np.hypot(params.v_xy_max, max(abs(params.v_z_min), abs(params.v_z_max)))) + max_wind_speed
    v_vec = np.array([v_max_3d, 0.0, 0.0], dtype=np.float64)
    return float(np.linalg.norm(compute_drag_accel(v_vec, params)))
