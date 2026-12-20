"""Unified controller suite: Algorithm 1 (Mode 1), 4 baselines, and 5 ablation variants.

Aligned with Section 4.5 (alg:realtime_filter), Section 6.1 (5 baselines),
Section 6.4 (tab:component_ablation, eq:timing_decomp).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import ExperimentConfig
from src.conformal.split_conformal import interval_uniform_scale
from src.control.allocation_cert import allocate_actuator_command, run_posterior_certification
from src.control.barriers import (
    UnifiedBarrierRow,
    build_occlusion_barrier_row,
    build_visible_barrier_row,
    evaluate_cvar_rollout_coeffs,
)
from src.control.mrm import select_multistep_mrm
from src.control.qp_solver import (
    solve_level1_qp_mode1,
    solve_level1_qp_mode2_cvar,
    solve_level2_lexicographic_qp,
)
from src.dynamics.polytope import build_robust_thrust_polytope
from src.dynamics.vehicle import (
    ActuatorCommand,
    VehicleState,
    compute_drag_accel,
    estimate_intra_step_drag_variation,
    max_drag_accel_over_domain,
    nominal_acceleration,
)
from src.predictor.inference import FrozenFlowPredictor, PredictionOutput
from src.sim.geometry import OcclusionSphere, build_occlusion_spheres, is_line_of_sight_clear
from src.sim.scenarios import NeighborAgent, ScenarioInstance


@dataclass
class ControllerStepResult:
    cmd: ActuatorCommand
    u_exec: np.ndarray
    u_ref: np.ndarray
    cert_state: str          # "SAFETY_VERIFIED", "SAFETY_DEGRADED", "SAFETY_UNVERIFIED"
    level_used: str          # "L1", "L2", "L3_MRM", "UNFILTERED"
    t_pred_ms: float
    t_tube_ms: float
    t_qp_ms: float
    t_cert_ms: float
    t_max_minus: float
    min_h_occ: float
    l1_feasible: bool


@dataclass
class ControllerFlags:
    method: str = "proposed_mode1"   # unfiltered, nominal_hocbf, worst_case_reach, cvar_mode2, proposed_mode1
    compensate_drag: bool = True
    pontryagin_wind: bool = True
    use_conformal_margin: bool = True
    use_occlusion_tube: bool = True
    use_level2_and_mrm: bool = True
    eps_cvar: float = 0.05
    q_conformal: float = 2.0
    k_rollouts_override: Optional[int] = None


def compute_nominal_guidance_u_ref(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    ego_goal: np.ndarray,
    pred_u_ref: np.ndarray,
    cruise_speed: float = 15.0,
) -> np.ndarray:
    """Blend frozen predictor reference acceleration with goal-directed corridor guidance."""
    to_goal = ego_goal - ego_pos
    dist = float(np.linalg.norm(to_goal))
    v_des = (to_goal / max(dist, 1e-6)) * min(cruise_speed, dist * 1.6)
    u_goal = np.clip(1.8 * (v_des - ego_vel), -7.5, 7.5)
    return 0.30 * np.clip(pred_u_ref, -7.5, 7.5) + 0.70 * u_goal


def step_controller(
    cfg: ExperimentConfig,
    flags: ControllerFlags,
    predictor: FrozenFlowPredictor,
    sc: ScenarioInstance,
    ego_state: VehicleState,
    neighbors: List[NeighborAgent],
    agent_hist_buf: np.ndarray,       # (N_max, H_hist, 9)
    t_k: float,
    step_idx: int,
) -> ControllerStepResult:
    """Execute one 20 Hz control cycle of the selected baseline or Algorithm 1."""
    dt = float(cfg.sim["dt"])
    g = float(cfg.sim["g"])
    rk4_sub = int(cfg.sim["rk4_substeps"])
    airspace_bounds = cfg.sim["airspace_bounds"]
    params = sc.ego_params
    n_max = int(cfg.pred["n_max_agents"])

    # ---- Phase 1: Upstream prediction & deploy-only visibility + Top-m screening (T_pred) ----
    t0 = time.perf_counter()
    vis_mask = np.zeros(n_max, dtype=np.float32)
    ag_dxy_dz = np.ones((n_max, 2), dtype=np.float64)
    visible_neighbors: Dict[int, NeighborAgent] = {}

    for j, ag in enumerate(neighbors[:n_max]):
        ag_dxy_dz[j] = [ag.d_xy, ag.d_z]
        if is_line_of_sight_clear(ego_state.pos, ag.pos, sc.buildings):
            vis_mask[j] = 1.0
            visible_neighbors[j] = ag

    ego_vec = np.concatenate([ego_state.pos, ego_state.vel, ego_state.acc])
    pred: PredictionOutput = predictor.predict(
        ego_state=ego_vec,
        ego_goal=sc.ego_goal,
        agent_hist=agent_hist_buf,
        agent_mask=vis_mask,
        agent_dxy_dz=ag_dxy_dz,
        k_override=flags.k_rollouts_override,
        seed=sc.seed * 1000 + step_idx,
    )
    u_ref = compute_nominal_guidance_u_ref(ego_state.pos, ego_state.vel, sc.ego_goal, pred.u_ref)
    t1 = time.perf_counter()

    # Fast path for Baseline (i): Unfiltered Generative Planner
    if flags.method == "unfiltered":
        _, _, t_max_m, _ = sc.wind.compute_reachable_ball_and_envelopes(
            ego_state.pos, ego_state.vel, params, dt, airspace_bounds, g
        )
        t2 = time.perf_counter()
        cmd = allocate_actuator_command(
            u_ref, ego_state.pos, ego_state.vel, t_k, ego_state.cmd, params,
            params.t_max, dt, sc.wind.nominal_wind, g, float(cfg.qp["tau_eval"]),
            enforce_effective_limit=False,
        )
        t3 = time.perf_counter()
        return ControllerStepResult(
            cmd=cmd, u_exec=u_ref, u_ref=u_ref, cert_state="SAFETY_UNVERIFIED",
            level_used="UNFILTERED", t_pred_ms=(t1 - t0) * 1e3,
            t_tube_ms=(t2 - t1) * 1e3, t_qp_ms=0.0, t_cert_ms=(t3 - t2) * 1e3,
            t_max_minus=t_max_m, min_h_occ=1.5, l1_feasible=False,
        )

    # ---- Phase 2: Reachability, wind/density envelope, polytope, and barrier assembly (T_tube) ----
    r_reach, eps_wind_plus, t_max_minus, env_certified = sc.wind.compute_reachable_ball_and_envelopes(
        ego_state.pos, ego_state.vel, params, dt, airspace_bounds, g
    )
    eps_track = float(cfg.wind["eps_track"])
    eps_tot_k = (eps_track + eps_wind_plus) if (flags.pontryagin_wind and flags.method != "nominal_hocbf") else 0.0

    v_air_k = ego_state.vel - sc.wind.nominal_wind(ego_state.pos, t_k)
    drag_k = compute_drag_accel(v_air_k, params)
    a_bar = (params.t_max / params.mass) + g + max_drag_accel_over_domain(params) + eps_wind_plus
    delta_d_max = estimate_intra_step_drag_variation(v_air_k, params, dt, a_bar)

    use_drag = flags.compensate_drag and (flags.method != "nominal_hocbf")
    polytope = build_robust_thrust_polytope(
        params=params,
        t_max_minus=t_max_minus if flags.method != "nominal_hocbf" else params.t_max,
        drag_accel_k=drag_k,
        delta_d_max=delta_d_max,
        eps_tot_k=eps_tot_k,
        m_tilt=int(cfg.safety["m_tilt"]),
        g=g,
        compensate_drag=use_drag,
    )

    # Occlusion spheres (disabled for nominal_hocbf and w/o occlusion ablation)
    if flags.use_occlusion_tube and flags.method not in ("nominal_hocbf",):
        occ_spheres = build_occlusion_spheres(
            ego_state.pos, ego_state.vel, sc.buildings,
            params.r_ego, float(cfg.safety["r_intr"]), float(cfg.safety["v_intr_max"]),
        )
    else:
        occ_spheres = []

    # Build unified barrier rows
    barriers: List[UnifiedBarrierRow] = []
    occ_barriers: List[UnifiedBarrierRow] = []
    cvar_agents: List[Tuple[np.ndarray, np.ndarray]] = []
    obs_next_for_cert: List[Tuple[np.ndarray, float, float]] = []
    obs_for_mrm: List[Tuple[np.ndarray, np.ndarray, float, float]] = []

    tau_ref = float(cfg.safety["tau_ref"])
    a1_def = float(cfg.safety["alpha1_default"])
    a2_def = float(cfg.safety["alpha2_default"])
    a_min = float(cfg.safety["alpha_min"])
    a_max = float(cfg.safety["alpha_max"])
    l_zoh = float(cfg.safety["l_zoh_uniform"])

    for j in pred.selected_idx:
        if j not in visible_neighbors:
            continue
        ag = visible_neighbors[j]
        obs_for_mrm.append((ag.pos, ag.vel, ag.d_xy, ag.d_z))
        obs_next_for_cert.append((pred.mean_ag[j, 1, 0:3], ag.d_xy, ag.d_z))

        if flags.method == "cvar_mode2":
            A_mat, b_rhs = evaluate_cvar_rollout_coeffs(
                ego_state.pos, ego_state.vel, pred.rollouts_ag[:, j, :, :],
                ag.d_xy, ag.d_z, eps_tot_k, dt, tau_ref, a1_def, a2_def, l_zoh,
            )
            cvar_agents.append((A_mat, b_rhs))
            continue

        sig_bar = interval_uniform_scale(pred.sigma_ag, j, 0)
        if flags.method == "worst_case_reach":
            # Conservative deterministic fixed-radius velocity-bounded reachability tube
            radii = (1.85, 2.2, 2.8)
            use_conf = True
            use_model = True
            use_zoh = True
        elif flags.method == "nominal_hocbf":
            radii = (0.0, 0.0, 0.0)
            use_conf = False
            use_model = False
            use_zoh = False
        else:
            radii = (
                flags.q_conformal * float(sig_bar[0]),
                flags.q_conformal * float(sig_bar[1]),
                flags.q_conformal * float(sig_bar[2]),
            )
            use_conf = flags.use_conformal_margin
            use_model = flags.pontryagin_wind
            use_zoh = True

        row = build_visible_barrier_row(
            ego_pos=ego_state.pos,
            ego_vel=ego_state.vel,
            obs_pos_hat=pred.mean_ag[j, 0, 0:3],
            obs_vel_hat=pred.mean_ag[j, 0, 3:6],
            obs_acc_hat=pred.mean_ag[j, 0, 6:9],
            d_xy=ag.d_xy,
            d_z=ag.d_z,
            radii_pva=radii,
            u_max_k=polytope.u_max_bound,
            eps_tot_k=eps_tot_k,
            dt=dt,
            tau_ref=tau_ref,
            alpha1_default=a1_def,
            alpha2_default=a2_def,
            alpha_min=a_min,
            alpha_max=a_max,
            l_zoh_uniform=l_zoh,
            use_conformal_margin=use_conf,
            use_model_margin=use_model,
            use_zoh_margin=use_zoh,
            is_intruder=ag.is_intruder,
            name=f"ag_{j}",
        )
        barriers.append(row)

    min_h_occ = 1.5
    for q_idx, sph in enumerate(occ_spheres):
        occ_row = build_occlusion_barrier_row(
            ego_state.pos, ego_state.vel, sph, eps_tot_k, dt,
            tau_ref, a1_def, a2_def, a_min, a_max, l_zoh, name=f"occ_{q_idx}",
        )
        min_h_occ = min(min_h_occ, occ_row.h_val)
        barriers.append(occ_row)
        occ_barriers.append(occ_row)

    t2 = time.perf_counter()

    # ---- Phase 3: Hierarchical Lexicographic QP Solving (T_QP) ----
    r_u = np.asarray(cfg.qp["r_u"], dtype=np.float64)
    eps_reg = float(cfg.qp["eps_reg"])
    w_corr = float(cfg.qp["w_corr"])
    eps_lex = float(cfg.qp["eps_lex"])
    tau_prim = float(cfg.qp["tau_prim"])
    tau_dual = float(cfg.qp["tau_dual"])
    s_crit = float(cfg.qp["s_crit"])
    tau_eval = float(cfg.qp["tau_eval"])

    compat_ok = all(row.alpha1_compat <= a_max for row in barriers)
    poly_nonempty = env_certified and polytope.is_nonempty()

    src_tier = "NONE"
    u_exec: Optional[np.ndarray] = None
    l1_feasible = False

    a_prev = nominal_acceleration(ego_state.pos, ego_state.vel, ego_state.cmd, t_k, params, sc.wind.nominal_wind, g)
    du_slew = max(0.8, min(params.omega_max * dt * g, params.t_dot_max * dt / params.mass) * 0.95)

    if compat_ok and poly_nonempty:
        if flags.method == "cvar_mode2":
            res_l1 = solve_level1_qp_mode2_cvar(
                u_ref, polytope, cvar_agents, occ_barriers, flags.eps_cvar,
                ego_state.pos, ego_state.vel, sc.corridor_y_center, sc.corridor_half_width,
                dt, r_u, eps_reg, w_corr, tau_prim, tau_dual,
            )
        else:
            res_l1 = solve_level1_qp_mode1(
                u_ref, polytope, barriers, ego_state.pos, ego_state.vel,
                sc.corridor_y_center, sc.corridor_half_width, dt,
                r_u, eps_reg, w_corr, tau_prim, tau_dual,
                a_prev=a_prev if flags.method != "nominal_hocbf" else None,
                du_slew_max=du_slew if flags.method != "nominal_hocbf" else None,
            )
            if res_l1.status != "SOLVED" and flags.method != "nominal_hocbf":
                res_l1 = solve_level1_qp_mode1(
                    u_ref, polytope, barriers, ego_state.pos, ego_state.vel,
                    sc.corridor_y_center, sc.corridor_half_width, dt,
                    r_u, eps_reg, w_corr, tau_prim, tau_dual,
                )
        if res_l1.status == "SOLVED" and res_l1.u_opt is not None:
            u_exec = res_l1.u_opt
            src_tier = "L1"
            l1_feasible = True

    if src_tier == "NONE" and poly_nonempty and flags.use_level2_and_mrm and flags.method != "nominal_hocbf":
        res_l2 = solve_level2_lexicographic_qp(
            u_ref, polytope, barriers, ego_state.pos, ego_state.vel,
            sc.corridor_y_center, sc.corridor_half_width, dt,
            r_u, eps_reg, w_corr, eps_lex, s_crit, tau_prim, tau_dual,
            a_prev=a_prev, du_slew_max=du_slew * 1.15,
        )
        if res_l2.status != "SOLVED":
            res_l2 = solve_level2_lexicographic_qp(
                u_ref, polytope, barriers, ego_state.pos, ego_state.vel,
                sc.corridor_y_center, sc.corridor_half_width, dt,
                r_u, eps_reg, w_corr, eps_lex, s_crit, tau_prim, tau_dual,
            )
        if res_l2.status == "SOLVED" and res_l2.u_opt is not None:
            u_exec = res_l2.u_opt
            src_tier = "L2"

    t3 = time.perf_counter()

    # ---- Phase 4: Actuator Allocation, Posterior Certification & Tier-3 MRM (T_cert) ----
    delta_num_h = float(cfg.safety["l_h_rk4"]) * float(cfg.safety["e_total_rk4"])

    if u_exec is not None:
        cmd = allocate_actuator_command(
            u_exec, ego_state.pos, ego_state.vel, t_k, ego_state.cmd, params,
            t_max_minus if flags.method != "nominal_hocbf" else params.t_max,
            dt, sc.wind.nominal_wind, g, tau_eval,
            enforce_effective_limit=(flags.method != "nominal_hocbf"),
        )
        if flags.method == "nominal_hocbf":
            # Nominal baseline does not run posterior certification or multi-step MRM
            t4 = time.perf_counter()
            return ControllerStepResult(
                cmd=cmd, u_exec=u_exec, u_ref=u_ref, cert_state="SAFETY_VERIFIED",
                level_used="L1", t_pred_ms=(t1 - t0) * 1e3, t_tube_ms=(t2 - t1) * 1e3,
                t_qp_ms=(t3 - t2) * 1e3, t_cert_ms=(t4 - t3) * 1e3,
                t_max_minus=t_max_minus, min_h_occ=min_h_occ, l1_feasible=True,
            )

        cert = run_posterior_certification(
            u_exec=u_exec, cmd=cmd, prev_cmd=ego_state.cmd,
            pos_k=ego_state.pos, vel_k=ego_state.vel, t_k=t_k, dt=dt,
            rk4_substeps=rk4_sub, params=params, t_max_minus=t_max_minus,
            eps_track=eps_track, tau_eval=tau_eval, delta_num_h=delta_num_h,
            airspace_bounds=airspace_bounds, wind_nom_fn=sc.wind.nominal_wind,
            obs_next_positions=obs_next_for_cert, occ_spheres=occ_spheres,
            g=g, is_level2=(src_tier == "L2"),
        )
        if cert.passed:
            t4 = time.perf_counter()
            cstate = "SAFETY_VERIFIED" if src_tier == "L1" else "SAFETY_DEGRADED"
            return ControllerStepResult(
                cmd=cmd, u_exec=u_exec, u_ref=u_ref, cert_state=cstate,
                level_used=src_tier, t_pred_ms=(t1 - t0) * 1e3, t_tube_ms=(t2 - t1) * 1e3,
                t_qp_ms=(t3 - t2) * 1e3, t_cert_ms=(t4 - t3) * 1e3,
                t_max_minus=t_max_minus, min_h_occ=min_h_occ, l1_feasible=l1_feasible,
            )

    # Step 17: Tier-3 Multi-Step Cumulative Reachable-Set Contingency MRM
    cmd_mrm = select_multistep_mrm(
        pos_k=ego_state.pos, vel_k=ego_state.vel, t_k=t_k, prev_cmd=ego_state.cmd,
        params=params, wind=sc.wind, dt=dt, h_mrm=int(cfg.qp["h_mrm"]),
        airspace_bounds=airspace_bounds, obs_states=obs_for_mrm,
        occ_spheres=occ_spheres, emergency_zones=sc.emergency_zones,
        g=g, tau_eval=tau_eval, single_step_hover_only=(not flags.use_level2_and_mrm),
    )
    t4 = time.perf_counter()
    return ControllerStepResult(
        cmd=cmd_mrm, u_exec=np.zeros(3, dtype=np.float64), u_ref=u_ref,
        cert_state="SAFETY_UNVERIFIED", level_used="L3_MRM",
        t_pred_ms=(t1 - t0) * 1e3, t_tube_ms=(t2 - t1) * 1e3,
        t_qp_ms=(t3 - t2) * 1e3, t_cert_ms=(t4 - t3) * 1e3,
        t_max_minus=t_max_minus, min_h_occ=min_h_occ, l1_feasible=False,
    )
