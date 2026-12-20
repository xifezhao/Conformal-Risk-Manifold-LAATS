"""Tier 3 multi-step cumulative reachable-set contingency MRM selector.

Aligned with Section 4.5 (eq:mrm_cum_45) and Algorithm 1 Step 17:
  Evaluates a structured contingency library (safe hover-hold, vertical climb-out,
  lateral evade, and diversion toward designated emergency zones Z_mrm) under
  stage-wise cumulative reachable wind/thrust bounds with a strict 3-level
  lexicographic criterion, backed by an independent emergency hover fallback.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.config import VehicleParams
from src.control.allocation_cert import allocate_actuator_command
from src.dynamics.vehicle import ActuatorCommand, E3, rk4_step_nominal
from src.dynamics.wind_field import UrbanWindField
from src.sim.geometry import OcclusionSphere


def _build_mrm_candidate_targets(
    pos_k: np.ndarray,
    vel_k: np.ndarray,
    emergency_zones: List[np.ndarray],
) -> List[Tuple[str, np.ndarray]]:
    """Construct finite contingency library U_lib: hover, climb-out, lateral offsets, and Z_mrm diversions."""
    cands: List[Tuple[str, np.ndarray]] = [
        ("hover_brake", -1.8 * vel_k),
        ("vertical_climb", np.array([-1.0 * vel_k[0], -1.0 * vel_k[1], 2.5], dtype=np.float64)),
        ("evade_left_climb", np.array([-0.5 * vel_k[0], 2.2, 1.5], dtype=np.float64)),
        ("evade_right_climb", np.array([-0.5 * vel_k[0], -2.2, 1.5], dtype=np.float64)),
    ]
    for idx, z_mrm in enumerate(emergency_zones):
        to_z = z_mrm - pos_k
        dist = float(np.linalg.norm(to_z))
        v_des = (to_z / max(dist, 1e-6)) * min(6.0, dist)
        u_div = np.clip(1.2 * (v_des - vel_k), -3.0, 3.0)
        cands.append((f"divert_z{idx}", u_div))
    return cands


def select_multistep_mrm(
    pos_k: np.ndarray,
    vel_k: np.ndarray,
    t_k: float,
    prev_cmd: ActuatorCommand,
    params: VehicleParams,
    wind: UrbanWindField,
    dt: float,
    h_mrm: int,
    airspace_bounds: Dict[str, float],
    obs_states: List[Tuple[np.ndarray, np.ndarray, float, float]],  # (p_o, v_o, d_xy, d_z)
    occ_spheres: List[OcclusionSphere],
    emergency_zones: List[np.ndarray],
    g: float = 9.81,
    tau_eval: float = 1e-3,
    single_step_hover_only: bool = False,
) -> ActuatorCommand:
    """Select risk-minimizing MRM command q_0^MRM (eq:mrm_cum_45)."""
    if single_step_hover_only:
        # Ablation variant: immediate single-step hover fallback
        u_hover = np.clip(-2.0 * vel_k, -3.0, 3.0)
        _, _, t_max_m, _ = wind.compute_reachable_ball_and_envelopes(
            pos_k, vel_k, params, dt, airspace_bounds, g
        )
        return allocate_actuator_command(
            u_hover, pos_k, vel_k, t_k, prev_cmd, params, max(t_max_m, params.mass * g + 10.0),
            dt, wind.nominal_wind, g, tau_eval,
        )

    # Evaluate candidates over sub-sampled multi-step horizon (step stride 8 -> 5 stages covering 2.0 s)
    stride = max(1, h_mrm // 5)
    stage_dt = dt * stride
    n_stages = max(1, h_mrm // stride)

    # Precompute conservative cumulative reachable thrust ceiling once for MRM horizon
    _, _, t_max_base, env_ok = wind.compute_reachable_ball_and_envelopes(
        pos_k, vel_k, params, stage_dt * n_stages, airspace_bounds, g
    )
    t_max_mrm = max(t_max_base, params.mass * g + 5.0) if not env_ok else t_max_base

    candidates = _build_mrm_candidate_targets(pos_k, vel_k, emergency_zones)
    best_key = (float("inf"), float("inf"), float("inf"))
    best_q0: ActuatorCommand | None = None

    for _, u_cand in candidates:
        p = pos_k.copy()
        v = vel_k.copy()
        q_prev = prev_cmd
        q0_saved: ActuatorCommand | None = None

        max_intrusion = 0.0
        geo_excursion = 0.0
        energy_cost = 0.0

        for s in range(n_stages):
            t_s = t_k + s * stage_dt
            u_s = u_cand if s == 0 else np.clip(0.6 * u_cand - 0.8 * v, -3.5, 3.5)
            q_s = allocate_actuator_command(
                u_s, p, v, t_s, q_prev, params, t_max_mrm, dt, wind.nominal_wind, g, tau_eval
            )
            if s == 0:
                q0_saved = q_s

            p, v, _ = rk4_step_nominal(p, v, q_s, t_s, stage_dt, 1, params, wind.nominal_wind, g)
            q_prev = q_s

            # Level 1 criterion: max multi-step collision / downwash intrusion
            for p_o0, v_o0, d_xy, d_z in obs_states:
                p_o_s = p_o0 + v_o0 * ((s + 1) * stage_dt)
                dp = p - p_o_s
                h_val = (dp[0] ** 2 + dp[1] ** 2) / (d_xy ** 2) + (dp[2] ** 2) / (d_z ** 2) - 1.0
                if h_val < 0.0:
                    max_intrusion = max(max_intrusion, -float(h_val))
            for sph in occ_spheres:
                r_s = sph.r_eff + sph.v_expand * min((s + 1) * stage_dt, 1.5)
                dp = p - sph.center
                h_val = (float(np.dot(dp, dp)) - r_s ** 2) / (sph.r_eff ** 2)
                if h_val < 0.0:
                    max_intrusion = max(max_intrusion, -float(h_val))

            # Level 2 criterion: attitude tilt & geofence excursion
            tilt_pen = max(0.0, 1.0 - float(np.dot(q_s.z_b, E3)))
            ex_x = max(0.0, airspace_bounds["xmin"] - p[0], p[0] - airspace_bounds["xmax"])
            ex_y = max(0.0, airspace_bounds["ymin"] - p[1], p[1] - airspace_bounds["ymax"])
            ex_z = max(0.0, airspace_bounds["zmin"] - p[2], p[2] - airspace_bounds["zmax"])
            geo_excursion += tilt_pen + ex_x + ex_y + ex_z

            # Level 3 criterion: stopping / energy deviation
            energy_cost += float(np.dot(v, v)) * 0.05

        if q0_saved is not None:
            # Strict 3-level lexicographic tuple comparison
            key = (round(max_intrusion, 4), round(geo_excursion, 4), energy_cost)
            if key < best_key:
                best_key = key
                best_q0 = q0_saved

    if best_q0 is not None:
        return best_q0

    # Independent actuator-level emergency hover fallback
    t_hover = float(np.clip(params.mass * g, params.t_min + tau_eval, params.t_max - tau_eval))
    return ActuatorCommand(thrust=t_hover, z_b=E3.copy()).normalized()
