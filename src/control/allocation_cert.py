"""Differential-flatness actuator allocation projection and 4-check posterior certification.

Aligned with Section 4.5 (eq:act_alloc_45, eq:zero_vio_aero) and Algorithm 1 Steps 13--16.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np

from src.config import VehicleParams
from src.dynamics.vehicle import (
    ActuatorCommand,
    E3,
    check_compact_domain,
    compute_drag_accel,
    nominal_acceleration,
    rk4_step_nominal,
)
from src.sim.geometry import OcclusionSphere


@dataclass
class CertificationReport:
    passed: bool
    domain_ok: bool
    aero_zero_vio_ok: bool
    track_ok: bool
    rk4_safety_ok: bool
    e_track_norm: float
    min_h_rk4: float


def _project_unit_vector_to_cone(z_des: np.ndarray, axis: np.ndarray, max_angle_rad: float) -> np.ndarray:
    """Project unit vector z_des onto spherical cap {z in S^2 : z^T axis >= cos(max_angle)}."""
    z = z_des / max(float(np.linalg.norm(z_des)), 1e-12)
    ax = axis / max(float(np.linalg.norm(axis)), 1e-12)
    cos_ang = float(np.clip(np.dot(z, ax), -1.0, 1.0))
    cos_lim = math.cos(max_angle_rad)
    if cos_ang >= cos_lim:
        return z
    tang = z - cos_ang * ax
    t_norm = float(np.linalg.norm(tang))
    if t_norm < 1e-12:
        # Pick arbitrary orthogonal unit vector
        ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        tang = ref - float(np.dot(ref, ax)) * ax
        t_norm = float(np.linalg.norm(tang))
    tang = tang / t_norm
    return cos_lim * ax + math.sin(max_angle_rad) * tang


def allocate_actuator_command(
    u_exec: np.ndarray,
    pos_k: np.ndarray,
    vel_k: np.ndarray,
    t_k: float,
    prev_cmd: ActuatorCommand,
    params: VehicleParams,
    t_max_minus: float,
    dt: float,
    wind_nom_fn: Callable[[np.ndarray, float], np.ndarray],
    g: float = 9.81,
    tau_eval: float = 1e-3,
    enforce_effective_limit: bool = True,
) -> ActuatorCommand:
    """Differential-flatness mapping + projection onto compact actuator set Q_t (eq:act_alloc_45)."""
    v_air_k = vel_k - wind_nom_fn(pos_k, t_k)
    d_k = compute_drag_accel(v_air_k, params)
    f_des = params.mass * (u_exec + g * E3 + d_k)
    t_des = float(np.linalg.norm(f_des))
    z_des = f_des / max(t_des, 1e-9) if t_des > 1e-9 else E3.copy()

    # Enforce tilt bound theta_max and tilt slew-rate omega_max * dt
    max_tilt = max(0.01, params.theta_max_rad - 2.0 * tau_eval) if enforce_effective_limit else params.theta_max_rad
    z_proj = _project_unit_vector_to_cone(z_des, E3, max_tilt)
    z_proj = _project_unit_vector_to_cone(z_proj, prev_cmd.z_b, params.omega_max * dt)
    # Re-enforce absolute tilt bound after slew projection
    z_proj = _project_unit_vector_to_cone(z_proj, E3, max_tilt)

    # Thrust clamp against [T_min, T_max_minus] and thrust slew-rate T_dot_max * dt
    t_hi = (min(params.t_max, t_max_minus) - 2.0 * tau_eval) if enforce_effective_limit else params.t_max
    t_lo = (params.t_min + 2.0 * tau_eval) if enforce_effective_limit else params.t_min
    t_slew_lo = prev_cmd.thrust - params.t_dot_max * dt
    t_slew_hi = prev_cmd.thrust + params.t_dot_max * dt
    lo = max(t_lo, t_slew_lo)
    hi = min(t_hi, t_slew_hi)
    if lo <= hi:
        t_proj = float(np.clip(t_des, lo, hi))
    else:
        t_proj = float(np.clip(prev_cmd.thrust, t_lo, max(t_lo, t_hi)))

    return ActuatorCommand(thrust=t_proj, z_b=z_proj).normalized()


def run_posterior_certification(
    u_exec: np.ndarray,
    cmd: ActuatorCommand,
    prev_cmd: ActuatorCommand,
    pos_k: np.ndarray,
    vel_k: np.ndarray,
    t_k: float,
    dt: float,
    rk4_substeps: int,
    params: VehicleParams,
    t_max_minus: float,
    eps_track: float,
    tau_eval: float,
    delta_num_h: float,
    airspace_bounds: Dict[str, float],
    wind_nom_fn: Callable[[np.ndarray, float], np.ndarray],
    obs_next_positions: List[Tuple[np.ndarray, float, float]],  # (p_o(t_{k+1}), d_xy, d_z)
    occ_spheres: List[OcclusionSphere],
    g: float = 9.81,
    is_level2: bool = False,
) -> CertificationReport:
    """Execute the 4 posterior certification checks (Algorithm 1 Step 14, eq:zero_vio_aero)."""
    # 1) RK4 nominal rollout & domain check across all substeps
    p_next, v_next, sub_pos = rk4_step_nominal(
        pos_k, vel_k, cmd, t_k, dt, rk4_substeps, params, wind_nom_fn, g
    )
    domain_ok = check_compact_domain(p_next, v_next, airspace_bounds, params)
    for sp in sub_pos:
        if not (
            airspace_bounds["xmin"] <= sp[0] <= airspace_bounds["xmax"]
            and airspace_bounds["ymin"] <= sp[1] <= airspace_bounds["ymax"]
            and airspace_bounds["zmin"] <= sp[2] <= airspace_bounds["zmax"]
        ):
            domain_ok = False
            break

    # 2) Zero-violation thrust and tilt certification (eq:zero_vio_aero)
    thrust_ok = (params.t_min + tau_eval) <= cmd.thrust <= (t_max_minus - tau_eval)
    tilt_ok = float(np.dot(cmd.z_b, E3)) >= (params.cos_theta_max + tau_eval)
    slew_t_ok = abs(cmd.thrust - prev_cmd.thrust) <= (params.t_dot_max * dt + 1e-6)
    cos_slew = float(np.clip(np.dot(cmd.z_b, prev_cmd.z_b), -1.0, 1.0))
    slew_w_ok = math.acos(cos_slew) <= (params.omega_max * dt + 1e-5)
    aero_ok = bool(thrust_ok and tilt_ok and slew_t_ok and slew_w_ok)

    # 3) Tracking residual check ||e_track||_2 <= eps_track
    a_nom = nominal_acceleration(pos_k, vel_k, cmd, t_k, params, wind_nom_fn, g)
    e_track_norm = float(np.linalg.norm(a_nom - u_exec))
    track_ok = e_track_norm <= (eps_track + 1e-6)

    # 4) Discrete RK4 safety verification h_bar_i(x_{k+1}^num) >= delta_num^h
    min_h = float("inf")
    for p_o_next, d_xy, d_z in obs_next_positions:
        dp = p_next - p_o_next
        h_val = (dp[0] ** 2 + dp[1] ** 2) / (d_xy ** 2) + (dp[2] ** 2) / (d_z ** 2) - 1.0
        min_h = min(min_h, float(h_val))
    for sph in occ_spheres:
        r_next = sph.r_eff + sph.v_expand * dt
        dp = p_next - sph.center
        h_val = (float(np.dot(dp, dp)) - r_next ** 2) / (sph.r_eff ** 2)
        min_h = min(min_h, float(h_val))

    # For Level-2 degraded steps, require strictly positive clearance (> 0); Level-1 requires >= delta_num_h
    h_thresh = 0.0 if is_level2 else delta_num_h
    rk4_safety_ok = (min_h >= h_thresh) if np.isfinite(min_h) else True

    passed = bool(domain_ok and aero_ok and track_ok and rk4_safety_ok)
    return CertificationReport(
        passed=passed,
        domain_ok=domain_ok,
        aero_zero_vio_ok=aero_ok,
        track_ok=track_ok,
        rk4_safety_ok=rk4_safety_ok,
        e_track_norm=e_track_norm,
        min_h_rk4=min_h if np.isfinite(min_h) else 999.0,
    )
