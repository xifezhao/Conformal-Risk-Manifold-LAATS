"""Closed-loop episode simulator, metric computation, and multi-seed aggregation.

Aligned with Section 6.1--6.4 (tab:main_benchmark, tab:component_ablation,
tab:runtime_breakdown, fig:pareto, fig:case_studies, fig:sensitivity).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.config import ExperimentConfig
from src.control.controllers import ControllerFlags, step_controller
from src.dynamics.vehicle import E3, compute_drag_accel, rk4_step_actual
from src.predictor.flow_matching import ChannelStats, TopologyFlowMatchingNet
from src.predictor.inference import FrozenFlowPredictor
from src.sim.scenarios import ScenarioInstance, build_scenario


def load_frozen_predictor(
    ckpt_path: Path,
    cfg: ExperimentConfig,
    device: Optional[torch.device] = None,
) -> FrozenFlowPredictor:
    """Load frozen Stage 1 predictor phi* checkpoint."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    mcfg = ckpt["model_cfg"]
    model = TopologyFlowMatchingNet(
        horizon_steps=int(mcfg["horizon_steps"]),
        history_steps=int(mcfg["history_steps"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        num_heads=int(mcfg["num_heads"]),
        num_layers=int(mcfg["num_layers"]),
        n_modes=int(mcfg["n_modes"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    stats_ego = ChannelStats(
        mean=torch.as_tensor(ckpt["stats_ego_mean"], dtype=torch.float32),
        std=torch.as_tensor(ckpt["stats_ego_std"], dtype=torch.float32),
    )
    stats_ag = ChannelStats(
        mean=torch.as_tensor(ckpt["stats_ag_mean"], dtype=torch.float32),
        std=torch.as_tensor(ckpt["stats_ag_std"], dtype=torch.float32),
    )
    pcfg = cfg.pred
    ccfg = cfg.conf
    return FrozenFlowPredictor(
        model=model,
        stats_ego=stats_ego,
        stats_ag=stats_ag,
        sigma_min=tuple(float(x) for x in ccfg["sigma_min"]),
        n_ode_steps=int(pcfg["n_ode_steps"]),
        n_resamp=int(pcfg["n_resamp"]),
        k_rollouts=int(pcfg["k_rollouts"]),
        m_screen=int(pcfg["m_screen"]),
        tau_look=float(pcfg["tau_look"]),
        r_screen=float(pcfg["r_screen"]),
        device=dev,
    )


def run_episode(
    cfg: ExperimentConfig,
    flags: ControllerFlags,
    predictor: FrozenFlowPredictor,
    scenario_id: int,
    seed: int,
    n_agents: int = 20,
    gust_peak_override: Optional[float] = None,
    occlusion_window: float = 1.0,
    record_trace: bool = False,
    scenario_override: Optional[ScenarioInstance] = None,
    gust_scale_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute one closed-loop episode and return operational, safety, and timing metrics."""
    if scenario_override is not None:
        sc = scenario_override
    else:
        sc = build_scenario(
            scenario_id=scenario_id,
            cfg=cfg,
            seed=seed,
            n_agents=n_agents,
            gust_peak_override=gust_peak_override,
            occlusion_window=occlusion_window,
        )
    dt = float(cfg.sim["dt"])
    g = float(cfg.sim["g"])
    rk4_sub = int(cfg.sim["rk4_substeps"])
    n_steps = int(round(float(cfg.sim["episode_duration"]) / dt))
    h_hist = int(cfg.pred["history_steps"])
    n_max = int(cfg.pred["n_max_agents"])
    r_u = np.asarray(cfg.qp["r_u"], dtype=np.float64)

    ego = sc.ego_state.copy()
    neighbors = [ag.copy() for ag in sc.neighbors]
    rng = np.random.default_rng(seed + 7777)

    # Initialize observation history buffer by back-extrapolating initial velocities
    hist_buf = np.zeros((n_max, h_hist, 9), dtype=np.float64)
    for j, ag in enumerate(neighbors[:n_max]):
        for h_i in range(h_hist):
            back_t = (h_hist - 1 - h_i) * dt
            hist_buf[j, h_i, 0:3] = ag.pos - ag.vel * back_t
            hist_buf[j, h_i, 3:6] = ag.vel
            hist_buf[j, h_i, 6:9] = ag.acc

    collided = False
    downwash_viols = 0
    aero_viols = 0
    ver_steps = 0
    deg_steps = 0
    mrm_steps = 0
    false_ver_steps = 0

    jerks: List[float] = []
    e_ints: List[float] = []
    t_pred_list: List[float] = []
    t_tube_list: List[float] = []
    t_qp_list: List[float] = []
    t_cert_list: List[float] = []
    cert_state_list: List[str] = []

    trace: Dict[str, List[Any]] = {
        "t": [], "ego_pos": [], "intr_pos": [], "h_occ": [], "thrust_ratio": [], "cert": [],
    }

    init_dist = float(np.linalg.norm(sc.ego_goal - ego.pos))
    nom_time = init_dist / 11.5
    goal_reached_time: Optional[float] = None
    prev_acc = ego.acc.copy()

    gust_scale_ag = float(gust_scale_override) if gust_scale_override is not None else (0.35 if scenario_id != 3 else 0.75)
    steps_run = 0

    for step in range(n_steps):
        t_k = step * dt
        sc.wind.step_ou(dt)

        res = step_controller(
            cfg=cfg, flags=flags, predictor=predictor, sc=sc,
            ego_state=ego, neighbors=neighbors, agent_hist_buf=hist_buf,
            t_k=t_k, step_idx=step,
        )

        # Propagate actual ego physics via 4-substep RK4
        p_next, v_next, a_next = rk4_step_actual(
            ego.pos, ego.vel, res.cmd, t_k, dt, rk4_sub,
            sc.ego_params, sc.wind.true_wind, sc.wind.gust_acceleration, g,
        )
        # Propagate neighbors
        for ag in neighbors:
            ag.step(dt, t_k, rng, gust_scale=gust_scale_ag)

        # Shift history buffer
        hist_buf[:, :-1, :] = hist_buf[:, 1:, :]
        for j, ag in enumerate(neighbors[:n_max]):
            hist_buf[j, -1, 0:3] = ag.pos
            hist_buf[j, -1, 3:6] = ag.vel
            hist_buf[j, -1, 6:9] = ag.acc

        # Audit physical safety & aerodynamic violations
        step_downwash_viol = False
        for ag in neighbors:
            dp = p_next - ag.pos
            dist = float(np.linalg.norm(dp))
            if dist < (sc.ego_params.r_ego + ag.r_body):
                collided = True
            h_dw = (dp[0] ** 2 + dp[1] ** 2) / (ag.d_xy ** 2) + (dp[2] ** 2) / (ag.d_z ** 2) - 1.0
            if h_dw < 0.0:
                step_downwash_viol = True
        for bld in sc.buildings:
            if bld.contains(p_next, margin=sc.ego_params.r_ego):
                collided = True

        if step_downwash_viol:
            downwash_viols += 1

        # Aerodynamic limit check BEFORE actuator clipping (commanded u_exec under true drag & wind)
        if res.level_used == "L3_MRM":
            thrust_viol = (res.cmd.thrust < sc.ego_params.t_min - 1e-4) or (res.cmd.thrust > res.t_max_minus + 1e-4)
            tilt_viol = float(np.dot(res.cmd.z_b, E3)) < (sc.ego_params.cos_theta_max - 1e-4)
        else:
            v_air_true = ego.vel - sc.wind.true_wind(ego.pos, t_k)
            d_true = compute_drag_accel(v_air_true, sc.ego_params)
            e_gust_true = sc.wind.gust_acceleration(ego.pos, t_k)
            f_req = sc.ego_params.mass * (res.u_exec + g * E3 + d_true - e_gust_true)
            t_req = float(np.linalg.norm(f_req))
            z_req = f_req / max(t_req, 1e-9)
            thrust_viol = (t_req < sc.ego_params.t_min - 1e-4) or (t_req > res.t_max_minus + 1e-4)
            tilt_viol = float(np.dot(z_req, E3)) < (sc.ego_params.cos_theta_max - 1e-4)
        if thrust_viol or tilt_viol:
            aero_viols += 1

        # Theorem 5 false-verification audit: L1 verified yet safety violated
        if res.l1_feasible and res.cert_state == "SAFETY_VERIFIED" and (step_downwash_viol or collided):
            false_ver_steps += 1

        # Certification breakdown
        if res.cert_state == "SAFETY_VERIFIED":
            ver_steps += 1
        elif res.cert_state == "SAFETY_DEGRADED":
            deg_steps += 1
        else:
            mrm_steps += 1

        # Control smoothness & intervention energy
        jerk_norm = float(np.linalg.norm(a_next - prev_acc)) / dt
        jerks.append(jerk_norm)
        du = res.u_exec - res.u_ref
        e_ints.append(float(np.sum(r_u * du * du)))

        t_pred_list.append(res.t_pred_ms)
        t_tube_list.append(res.t_tube_ms)
        t_qp_list.append(res.t_qp_ms)
        t_cert_list.append(res.t_cert_ms)
        cert_state_list.append(res.cert_state)

        if record_trace:
            trace["t"].append(round(t_k, 3))
            trace["ego_pos"].append([round(float(x), 3) for x in p_next])
            if neighbors:
                trace["intr_pos"].append([round(float(x), 3) for x in neighbors[0].pos])
            trace["h_occ"].append(round(float(res.min_h_occ), 4))
            trace["thrust_ratio"].append(round(float(res.cmd.thrust / max(res.t_max_minus, 1.0)), 4))
            trace["cert"].append(res.cert_state)

        prev_acc = a_next.copy()
        ego.pos = p_next
        ego.vel = v_next
        ego.acc = a_next
        ego.cmd = res.cmd
        steps_run += 1

        if goal_reached_time is None and float(np.linalg.norm(sc.ego_goal - ego.pos)) < 4.5:
            goal_reached_time = (step + 1) * dt
            if not record_trace:
                break

    elapsed = goal_reached_time if goal_reached_time is not None else steps_run * dt
    rem_dist = float(np.linalg.norm(sc.ego_goal - ego.pos))
    progress_frac = float(np.clip((init_dist - rem_dist) / max(init_dist, 1.0), 0.0, 1.0))
    delay_s = max(0.0, (elapsed + rem_dist / 10.0) - nom_time)

    # Corridor throughput (conflict-free aircraft/hour scaled by fleet density N & completion efficiency)
    effective_cycle_s = max(nom_time + delay_s, 1.0)
    conflict_free_factor = 0.0 if collided else max(0.0, 1.0 - (downwash_viols / max(steps_run, 1)))
    throughput_ac_h = (3600.0 / effective_cycle_s) * (min(n_agents, 35) / 10.0) * (0.4 + 0.6 * progress_frac) * conflict_free_factor

    denom = max(steps_run, 1)
    out: Dict[str, Any] = {
        "scenario_id": scenario_id,
        "seed": seed,
        "method": flags.method,
        "collision_pct": 100.0 if collided else 0.0,
        "downwash_viol_pct": 100.0 * downwash_viols / denom,
        "aero_viol_pct": 100.0 * aero_viols / denom,
        "throughput_ac_h": float(throughput_ac_h),
        "delay_s": float(delay_s),
        "rms_jerk": float(np.sqrt(np.mean(np.square(jerks)))) if jerks else 0.0,
        "e_int": float(np.mean(e_ints)) if e_ints else 0.0,
        "ver_pct": 100.0 * ver_steps / denom,
        "deg_pct": 100.0 * deg_steps / denom,
        "mrm_pct": 100.0 * mrm_steps / denom,
        "infeas_fallback_pct": 100.0 * (deg_steps + mrm_steps) / denom,
        "false_verified_pct": 100.0 * false_ver_steps / denom,
        "steps_run": steps_run,
        "t_pred_ms": t_pred_list,
        "t_tube_ms": t_tube_list,
        "t_qp_ms": t_qp_list,
        "t_cert_ms": t_cert_list,
        "cert_states": cert_state_list,
    }
    if record_trace:
        out["trace"] = trace
    return out


def aggregate_seed_metrics(records: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Dict[str, float]]:
    """Aggregate metrics across seeds as Mean and Std."""
    by_seed: Dict[int, List[Dict[str, Any]]] = {}
    for rec in records:
        s = int(rec.get("seed_group", rec["seed"]))
        by_seed.setdefault(s, []).append(rec)

    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        seed_means = [float(np.mean([r[k] for r in grp])) for grp in by_seed.values()]
        summary[k] = {
            "mean": float(np.mean(seed_means)),
            "std": float(np.std(seed_means, ddof=0)),
        }
    return summary
