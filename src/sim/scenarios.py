"""Four urban LAATS operational scenarios (Scenarios 1--4) and neighbor motion models.

Aligned with Section 6.1:
  Scenario 1: High-density multi-corridor intersection merge (N in {10, 20, 30, 50})
  Scenario 2: Urban canyon building occlusion with non-cooperative intruder (W* in {0.5..2.0} s)
  Scenario 3: Severe spatially varying wind shear and gust front (OOD up to 2.8 m/s^2)
  Scenario 4: Vertiport terminal bottleneck and contingency MRM activation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import ExperimentConfig, VehicleParams
from src.dynamics.vehicle import ActuatorCommand, E3, VehicleState
from src.dynamics.wind_field import ShearJet, UrbanWindField
from src.sim.geometry import BuildingPrism


@dataclass
class NeighborAgent:
    agent_id: int
    kind: str                     # "uav" or "evtol"
    pos: np.ndarray               # (3,)
    vel: np.ndarray               # (3,)
    acc: np.ndarray               # (3,)
    goal: np.ndarray              # (3,)
    cruise_speed: float
    d_xy: float
    d_z: float
    r_body: float
    is_intruder: bool = False
    maneuver_mode: int = 0        # 0..5 corresponding to interaction mode
    maneuver_amp: float = 0.6     # stochastic tactical maneuver amplitude (m/s^2)
    phase: float = 0.0

    def copy(self) -> "NeighborAgent":
        return NeighborAgent(
            agent_id=self.agent_id,
            kind=self.kind,
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            acc=self.acc.copy(),
            goal=self.goal.copy(),
            cruise_speed=self.cruise_speed,
            d_xy=self.d_xy,
            d_z=self.d_z,
            r_body=self.r_body,
            is_intruder=self.is_intruder,
            maneuver_mode=self.maneuver_mode,
            maneuver_amp=self.maneuver_amp,
            phase=self.phase,
        )

    def step(self, dt: float, t: float, rng: np.random.Generator, gust_scale: float = 0.35) -> None:
        """Propagate neighbor kinematics with smooth multimodal tactical maneuvers."""
        to_goal = self.goal - self.pos
        dist = float(np.linalg.norm(to_goal))
        if dist > 1.0:
            v_des = (to_goal / dist) * min(self.cruise_speed, dist * 1.5)
        else:
            v_des = np.zeros(3, dtype=np.float64)

        # Smooth multimodal perturbation (lateral offset / altitude step / speed wave)
        lat_wave = self.maneuver_amp * np.sin(0.9 * t + self.phase)
        vert_wave = 0.45 * self.maneuver_amp * np.cos(0.7 * t + self.phase)
        a_cmd = 1.4 * (v_des - self.vel) + np.array([0.2 * lat_wave, lat_wave, vert_wave], dtype=np.float64)
        a_cmd = a_cmd + rng.normal(0.0, gust_scale, size=3)
        # Physical acceleration clamp
        a_norm = float(np.linalg.norm(a_cmd))
        a_max = 4.5 if self.kind == "uav" else 3.5
        if a_norm > a_max:
            a_cmd = a_cmd * (a_max / a_norm)

        # Smooth jerk-bounded transition
        da = a_cmd - self.acc
        da_max = 5.5 * dt
        da_norm = float(np.linalg.norm(da))
        if da_norm > da_max and da_norm > 1e-12:
            da = da * (da_max / da_norm)
        self.acc = self.acc + da
        self.vel = self.vel + self.acc * dt
        self.pos = self.pos + self.vel * dt + 0.5 * self.acc * (dt ** 2)


@dataclass
class ScenarioInstance:
    scenario_id: int              # 1, 2, 3, or 4
    seed: int
    ego_params: VehicleParams
    ego_state: VehicleState
    ego_goal: np.ndarray
    corridor_y_center: float
    corridor_half_width: float
    neighbors: List[NeighborAgent]
    buildings: List[BuildingPrism]
    wind: UrbanWindField
    emergency_zones: List[np.ndarray] = field(default_factory=list)
    meta: Dict[str, float] = field(default_factory=dict)


def make_hover_state(pos: np.ndarray, vel: np.ndarray, params: VehicleParams, g: float = 9.81) -> VehicleState:
    from src.dynamics.vehicle import compute_drag_accel

    d0 = compute_drag_accel(vel.astype(np.float64), params)
    f0 = params.mass * (g * E3 + d0)
    t0 = float(np.clip(np.linalg.norm(f0), params.t_min + 1.0, params.t_max - 1.0))
    z0 = f0 / max(float(np.linalg.norm(f0)), 1e-9)
    return VehicleState(
        pos=pos.astype(np.float64).copy(),
        vel=vel.astype(np.float64).copy(),
        acc=np.zeros(3, dtype=np.float64),
        cmd=ActuatorCommand(thrust=t0, z_b=z0).normalized(),
    )


def build_scenario(
    scenario_id: int,
    cfg: ExperimentConfig,
    seed: int,
    n_agents: int = 20,
    gust_peak_override: Optional[float] = None,
    occlusion_window: float = 1.0,
) -> ScenarioInstance:
    """Create a deterministic, self-contained Scenario 1--4 instance for a given seed."""
    rng = np.random.default_rng(seed)
    ego_params = cfg.uav
    g = float(cfg.sim["g"])
    wcfg = cfg.wind

    w_base_mag = float(rng.uniform(wcfg["w_base_range"][0], wcfg["w_base_range"][1]))
    w_angle = float(rng.uniform(-np.pi, np.pi))
    w_base = np.array([w_base_mag * np.cos(w_angle), w_base_mag * np.sin(w_angle), 0.0], dtype=np.float64)

    ego_pos = np.array([5.0, 0.0, 30.0], dtype=np.float64)
    ego_vel = np.array([10.0, 0.0, 0.0], dtype=np.float64)
    ego_goal = np.array([105.0, 0.0, 30.0], dtype=np.float64)

    buildings: List[BuildingPrism] = []
    jets: List[ShearJet] = []
    neighbors: List[NeighborAgent] = []
    emergency_zones = [
        np.array([50.0, -24.0, 15.0], dtype=np.float64),
        np.array([90.0, 22.0, 15.0], dtype=np.float64),
    ]
    gust_peak = float(wcfg["nominal_gust_max"])

    if scenario_id == 1:
        # High-density multi-corridor intersection merge
        n_neighbors = max(2, n_agents - 1)
        for i in range(n_neighbors):
            is_evtol = (i % 4 == 0)
            vp = cfg.evtol if is_evtol else cfg.uav
            # Distribute across crossing, opposing, and merging streams
            stream = i % 3
            if stream == 0:
                # Crossing stream from y < 0 to y > 0
                px = float(rng.uniform(22.0, 88.0))
                py = float(rng.uniform(-24.0, -9.0))
                pz = float(rng.uniform(22.0, 42.0))
                goal = np.array([px + float(rng.uniform(-8.0, 12.0)), float(rng.uniform(12.0, 26.0)), pz], dtype=np.float64)
            elif stream == 1:
                # Merging stream from +y into corridor
                px = float(rng.uniform(18.0, 82.0))
                py = float(rng.uniform(9.0, 24.0))
                pz = float(rng.uniform(24.0, 38.0))
                goal = np.array([px + 35.0, float(rng.uniform(-4.0, 4.0)), 30.0 + float(rng.uniform(-4.0, 4.0))], dtype=np.float64)
            else:
                # Opposing corridor traffic at nearby altitude layer
                px = float(rng.uniform(45.0, 105.0))
                py = float(rng.uniform(-8.0, 8.0))
                pz = float(rng.uniform(25.0, 38.0))
                goal = np.array([0.0, py, pz], dtype=np.float64)

            p0 = np.array([px, py, pz], dtype=np.float64)
            # Ensure initial safe separation from ego
            if np.linalg.norm((p0 - ego_pos) / np.array([vp.d_xy, vp.d_xy, vp.d_z])) < 1.8:
                p0[0] += 18.0
            dir_vec = goal - p0
            speed = float(rng.uniform(6.0, 12.0))
            v0 = dir_vec / max(float(np.linalg.norm(dir_vec)), 1e-6) * speed
            neighbors.append(
                NeighborAgent(
                    agent_id=i + 1,
                    kind="evtol" if is_evtol else "uav",
                    pos=p0,
                    vel=v0,
                    acc=np.zeros(3, dtype=np.float64),
                    goal=goal,
                    cruise_speed=speed,
                    d_xy=ego_params.d_xy if not is_evtol else 7.5,
                    d_z=ego_params.d_z if not is_evtol else 14.0,
                    r_body=vp.r_ego,
                    maneuver_mode=int(rng.integers(0, 6)),
                    maneuver_amp=float(rng.uniform(0.35, 0.95)),
                    phase=float(rng.uniform(0.0, 2.0 * np.pi)),
                )
            )
        jets.append(ShearJet(center=np.array([55.0, 15.0, 30.0]), velocity=np.array([1.5, -1.8, 0.0]), sigma=22.0))

    elif scenario_id == 2:
        # Urban canyon building occlusion with non-cooperative intruder emergence
        buildings = [
            BuildingPrism(32.0, 58.0, 8.0, 23.0, 0.0, 52.0),
            BuildingPrism(15.0, 42.0, -23.0, -10.0, 0.0, 46.0),
        ]
        # Intruder emerges from behind building corner (x=62..64, y>8) timed by W*
        intr_speed = float(np.clip(12.0 / max(occlusion_window, 0.4), 6.0, 14.5))
        intr_y0 = 10.0 + intr_speed * max(occlusion_window, 0.4) * 0.55
        intr_pos = np.array([63.0 + float(rng.uniform(-1.5, 1.5)), intr_y0, 30.0 + float(rng.uniform(-1.0, 1.0))], dtype=np.float64)
        intr_goal = np.array([60.0, -18.0, 30.0], dtype=np.float64)
        intr_dir = intr_goal - intr_pos
        intr_vel = intr_dir / max(float(np.linalg.norm(intr_dir)), 1e-6) * intr_speed
        neighbors.append(
            NeighborAgent(
                agent_id=1,
                kind="uav",
                pos=intr_pos,
                vel=intr_vel,
                acc=np.zeros(3, dtype=np.float64),
                goal=intr_goal,
                cruise_speed=intr_speed,
                d_xy=ego_params.d_xy,
                d_z=ego_params.d_z,
                r_body=float(cfg.safety["r_intr"]),
                is_intruder=True,
                maneuver_mode=4,
                maneuver_amp=0.35,
                phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            )
        )
        # Add background corridor traffic
        for i in range(1, min(8, max(4, n_agents // 3))):
            p0 = np.array([float(rng.uniform(35.0, 95.0)), float(rng.uniform(-6.0, 5.0)), float(rng.uniform(36.0, 46.0))], dtype=np.float64)
            goal = np.array([10.0, p0[1], p0[2]], dtype=np.float64)
            v0 = np.array([-float(rng.uniform(6.0, 10.0)), 0.0, 0.0], dtype=np.float64)
            neighbors.append(
                NeighborAgent(
                    agent_id=i + 1,
                    kind="uav",
                    pos=p0,
                    vel=v0,
                    acc=np.zeros(3, dtype=np.float64),
                    goal=goal,
                    cruise_speed=float(np.linalg.norm(v0)),
                    d_xy=ego_params.d_xy,
                    d_z=ego_params.d_z,
                    r_body=ego_params.r_ego,
                    maneuver_mode=int(rng.integers(0, 6)),
                    maneuver_amp=0.45,
                    phase=float(rng.uniform(0.0, 2.0 * np.pi)),
                )
            )
        jets.append(ShearJet(center=np.array([60.0, 9.0, 30.0]), velocity=np.array([1.2, -2.0, -0.3]), sigma=16.0))

    elif scenario_id == 3:
        # Severe spatially varying wind shear & gust front (OOD stress test)
        gust_peak = float(gust_peak_override) if gust_peak_override is not None else float(wcfg["ood_gust_max"])
        buildings = [BuildingPrism(28.0, 48.0, 11.0, 24.0, 0.0, 50.0)]
        jets = [
            ShearJet(center=np.array([52.0, 2.0, 30.0]), velocity=np.array([3.5, -5.5, -1.2]), sigma=18.0),
            ShearJet(center=np.array([76.0, -4.0, 32.0]), velocity=np.array([-2.5, 4.0, -0.8]), sigma=20.0),
        ]
        # Merging aircraft passing across the gust zone
        merge_p0 = np.array([16.0, -18.0, 31.5], dtype=np.float64)
        merge_goal = np.array([92.0, 4.0, 30.5], dtype=np.float64)
        m_dir = merge_goal - merge_p0
        m_vel = m_dir / max(float(np.linalg.norm(m_dir)), 1e-6) * 10.5
        neighbors.append(
            NeighborAgent(
                agent_id=1,
                kind="uav",
                pos=merge_p0,
                vel=m_vel,
                acc=np.zeros(3, dtype=np.float64),
                goal=merge_goal,
                cruise_speed=10.5,
                d_xy=ego_params.d_xy,
                d_z=ego_params.d_z,
                r_body=ego_params.r_ego,
                maneuver_mode=5,
                maneuver_amp=0.65,
                phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            )
        )
        for i in range(1, 8):
            p0 = np.array([float(rng.uniform(25.0, 90.0)), float(rng.uniform(-16.0, 14.0)), float(rng.uniform(24.0, 40.0))], dtype=np.float64)
            goal = np.array([p0[0] + float(rng.uniform(-30.0, 30.0)), -p0[1], p0[2]], dtype=np.float64)
            dvec = goal - p0
            spd = float(rng.uniform(6.0, 11.0))
            neighbors.append(
                NeighborAgent(
                    agent_id=i + 1,
                    kind="uav",
                    pos=p0,
                    vel=dvec / max(float(np.linalg.norm(dvec)), 1e-6) * spd,
                    acc=np.zeros(3, dtype=np.float64),
                    goal=goal,
                    cruise_speed=spd,
                    d_xy=ego_params.d_xy,
                    d_z=ego_params.d_z,
                    r_body=ego_params.r_ego,
                    maneuver_mode=int(rng.integers(0, 6)),
                    maneuver_amp=0.75,
                    phase=float(rng.uniform(0.0, 2.0 * np.pi)),
                )
            )

    else:
        # Scenario 4: Vertiport terminal bottleneck & contingency MRM activation
        ego_pos = np.array([15.0, 0.0, 28.0], dtype=np.float64)
        ego_vel = np.array([8.0, 0.0, -0.5], dtype=np.float64)
        ego_goal = np.array([75.0, 0.0, 16.0], dtype=np.float64)
        buildings = [
            BuildingPrism(68.0, 84.0, 12.0, 26.0, 0.0, 42.0),
            BuildingPrism(68.0, 84.0, -26.0, -12.0, 0.0, 42.0),
        ]
        # Dense converging terminal holding stream around x in [45, 78]
        for i in range(12):
            ang = 2.0 * np.pi * i / 12.0 + float(rng.uniform(-0.15, 0.15))
            rad = float(rng.uniform(10.0, 22.0))
            cx, cy = 62.0, 0.0
            p0 = np.array([cx + rad * np.cos(ang), cy + rad * np.sin(ang), float(rng.uniform(18.0, 34.0))], dtype=np.float64)
            # Holding orbit / converging arrival velocity
            tang = np.array([-np.sin(ang), np.cos(ang), -0.05], dtype=np.float64)
            spd = float(rng.uniform(5.0, 9.0))
            goal = np.array([cx - rad * np.cos(ang), cy - rad * np.sin(ang), 18.0], dtype=np.float64)
            neighbors.append(
                NeighborAgent(
                    agent_id=i + 1,
                    kind="uav" if i % 3 != 0 else "evtol",
                    pos=p0,
                    vel=tang / max(float(np.linalg.norm(tang)), 1e-6) * spd,
                    acc=np.zeros(3, dtype=np.float64),
                    goal=goal,
                    cruise_speed=spd,
                    d_xy=ego_params.d_xy,
                    d_z=ego_params.d_z,
                    r_body=ego_params.r_ego,
                    maneuver_mode=4,
                    maneuver_amp=0.85,
                    phase=float(rng.uniform(0.0, 2.0 * np.pi)),
                )
            )
        jets.append(ShearJet(center=np.array([62.0, 0.0, 22.0]), velocity=np.array([-2.0, 2.5, -1.0]), sigma=16.0))
        gust_peak = float(gust_peak_override) if gust_peak_override is not None else 1.4

    if gust_peak_override is not None and scenario_id != 3:
        gust_peak = float(gust_peak_override)

    wind = UrbanWindField(
        w_base=w_base,
        jets=jets,
        z0=float(wcfg["z0"]),
        z_ref=float(wcfg["z_ref"]),
        gamma_w=float(wcfg["gamma_w"]),
        tau_w=float(wcfg["tau_w"]),
        gust_peak=gust_peak,
        nominal_gust_bound=float(wcfg["nominal_gust_max"]),
        eps_w_est=float(wcfg["eps_w_est"]),
        eps_rho_est=float(wcfg["eps_rho_est"]),
        rho0=float(cfg.sim["rho0"]),
        seed=seed + 10007,
    )

    return ScenarioInstance(
        scenario_id=scenario_id,
        seed=seed,
        ego_params=ego_params,
        ego_state=make_hover_state(ego_pos, ego_vel, ego_params, g=g),
        ego_goal=ego_goal,
        corridor_y_center=0.0,
        corridor_half_width=14.0,
        neighbors=neighbors,
        buildings=buildings,
        wind=wind,
        emergency_zones=emergency_zones,
        meta={"n_agents": float(n_agents), "gust_peak": gust_peak, "occlusion_window": occlusion_window},
    )
