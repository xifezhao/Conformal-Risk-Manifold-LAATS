"""Independent scene-level dataset generator for D_train, D_cal, and D_test.

Ensures strict scene-level independence (no correlated consecutive frames pooled)
and produces a 10x refined continuous-time ground-truth grid over I_0 = [t_k, t_{k+1}]
for eq:emp_cov_metric coverage auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from src.config import ExperimentConfig
from src.sim.scenarios import NeighborAgent, ScenarioInstance, build_scenario


@dataclass
class SceneSample:
    """Single independent multi-agent scene snapshot + future ground-truth trajectories."""

    scenario_id: int
    ego_state: np.ndarray            # (9,) [p, v, a] at t_k
    ego_goal: np.ndarray             # (3,)
    ego_future: np.ndarray           # (H_p+1, 9) [p, v, a]
    agent_hist: np.ndarray           # (N_max, H_hist, 9)
    agent_future: np.ndarray         # (N_max, H_p+1, 9)
    agent_mask: np.ndarray           # (N_max,) in {0, 1}
    agent_dxy_dz: np.ndarray         # (N_max, 2)
    mode_label: int                  # discrete interaction mode in {0..5}
    # 10x refined continuous ground-truth over I_0 = [t_k, t_{k+1}] for coverage audit
    agent_fine_i0: np.ndarray        # (N_max, fine_steps+1, 9)


def _infer_interaction_mode(ego_p: np.ndarray, ego_v: np.ndarray, neighbors: List[NeighborAgent]) -> int:
    if not neighbors:
        return 5
    nearest = min(neighbors, key=lambda ag: float(np.linalg.norm(ag.pos - ego_p)))
    rel_p = nearest.pos - ego_p
    if abs(rel_p[2]) > 4.0:
        return 2 if rel_p[2] < 0 else 3  # Pass-Above / Pass-Below
    if rel_p[1] > 2.0:
        return 1  # Pass-Right
    if rel_p[1] < -2.0:
        return 0  # Pass-Left
    if float(np.dot(rel_p, ego_v)) > 0 and float(np.linalg.norm(rel_p)) < 15.0:
        return 4  # Yield/Hold
    return 5      # Merge-Ahead


def collect_independent_scene(
    cfg: ExperimentConfig,
    scenario_id: int,
    seed: int,
    n_agents: int = 20,
    gust_peak_override: float | None = None,
) -> SceneSample:
    """Roll out one independent scene and extract a single exchangeable (context, future) datum."""
    dt = float(cfg.sim["dt"])
    h_hist = int(cfg.pred["history_steps"])
    h_p = int(cfg.pred["horizon_steps"])
    n_max = int(cfg.pred["n_max_agents"])
    fine_factor = int(cfg.sim["fine_grid_factor"])

    sc: ScenarioInstance = build_scenario(
        scenario_id=scenario_id,
        cfg=cfg,
        seed=seed,
        n_agents=n_agents,
        gust_peak_override=gust_peak_override,
    )
    rng = np.random.default_rng(seed + 5555)
    # Warm-up random number of steps so scene epoch is uniformly distributed inside encounter
    warmup = int(rng.integers(h_hist + 5, h_hist + 45))
    total_steps = warmup + h_p + 1

    ego_p = sc.ego_state.pos.copy()
    ego_v = sc.ego_state.vel.copy()
    ego_a = np.zeros(3, dtype=np.float64)

    ego_traj = np.zeros((total_steps, 9), dtype=np.float64)
    n_active = min(len(sc.neighbors), n_max)
    ag_list = [ag.copy() for ag in sc.neighbors[:n_active]]
    ag_traj = np.zeros((n_max, total_steps, 9), dtype=np.float64)
    ag_mask = np.zeros(n_max, dtype=np.float32)
    ag_dxy_dz = np.ones((n_max, 2), dtype=np.float64)
    for j, ag in enumerate(ag_list):
        ag_mask[j] = 1.0
        ag_dxy_dz[j] = [ag.d_xy, ag.d_z]

    fine_i0 = np.zeros((n_max, fine_factor + 1, 9), dtype=np.float64)
    gust_scale = 0.35 if scenario_id != 3 else 0.95

    for step in range(total_steps):
        t = step * dt
        ego_traj[step] = np.concatenate([ego_p, ego_v, ego_a])
        for j, ag in enumerate(ag_list):
            ag_traj[j, step] = np.concatenate([ag.pos, ag.vel, ag.acc])

        # Record 10x fine trajectory over I_0 = [t_warmup, t_{warmup+1}]
        if step == warmup:
            fine_dt = dt / fine_factor
            for j, ag in enumerate(ag_list):
                fine_i0[j, 0] = np.concatenate([ag.pos, ag.vel, ag.acc])
            for f in range(1, fine_factor + 1):
                for j, ag in enumerate(ag_list):
                    ag.step(fine_dt, t + (f - 1) * fine_dt, rng, gust_scale=gust_scale)
                    fine_i0[j, f] = np.concatenate([ag.pos, ag.vel, ag.acc])
        else:
            for ag in ag_list:
                ag.step(dt, t, rng, gust_scale=gust_scale)

        # Simple nominal ego progress toward goal
        to_goal = sc.ego_goal - ego_p
        dist = float(np.linalg.norm(to_goal))
        v_des = (to_goal / max(dist, 1e-6)) * min(11.0, dist * 1.2)
        ego_a = np.clip(1.2 * (v_des - ego_v), -3.5, 3.5)
        ego_v = ego_v + ego_a * dt
        ego_p = ego_p + ego_v * dt + 0.5 * ego_a * (dt ** 2)

    ego_state_k = ego_traj[warmup].copy()
    ego_future = ego_traj[warmup : warmup + h_p + 1].copy()
    agent_hist = ag_traj[:, warmup - h_hist : warmup, :].copy()
    agent_future = ag_traj[:, warmup : warmup + h_p + 1, :].copy()
    mode_label = _infer_interaction_mode(ego_state_k[:3], ego_state_k[3:6], ag_list)

    return SceneSample(
        scenario_id=scenario_id,
        ego_state=ego_state_k,
        ego_goal=sc.ego_goal.copy(),
        ego_future=ego_future,
        agent_hist=agent_hist,
        agent_future=agent_future,
        agent_mask=ag_mask,
        agent_dxy_dz=ag_dxy_dz,
        mode_label=mode_label,
        agent_fine_i0=fine_i0,
    )


def generate_scene_dataset(
    cfg: ExperimentConfig,
    n_scenes: int,
    base_seed: int,
    scenarios: Tuple[int, ...] = (1, 2, 4),
    gust_peak_override: float | None = None,
) -> List[SceneSample]:
    """Generate a list of strictly independent scene samples."""
    samples: List[SceneSample] = []
    for i in range(n_scenes):
        sc_id = scenarios[i % len(scenarios)]
        samples.append(
            collect_independent_scene(
                cfg=cfg,
                scenario_id=sc_id,
                seed=base_seed + i * 31,
                n_agents=20,
                gust_peak_override=gust_peak_override,
            )
        )
    return samples
