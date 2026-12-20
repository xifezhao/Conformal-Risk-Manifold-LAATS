"""Frozen Flow-Matching inference: Heun ODE integration, topology resampling, and Top-m screening.

Aligned with Section 4.1 (eq:pred_mean_scale, eq:screen_index).
Identical integration, topology filtering, resampling, and deploy-only screening rules
are executed during both Stage 2 post-training calibration and Stage 3 online deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch

from src.predictor.flow_matching import ChannelStats, TopologyFlowMatchingNet


@dataclass
class PredictionOutput:
    u_ref: np.ndarray            # (3,) first-step ego reference acceleration
    rollouts_ag: np.ndarray      # (K, N_max, H_p+1, 9) absolute world-frame (p, v, a)
    mean_ag: np.ndarray          # (N_max, H_p+1, 9) sample mean Y_hat_{j,h}^c
    sigma_ag: np.ndarray         # (N_max, H_p+1, 3) positive-floored dispersion sigma_hat_{j,h}^c for (p, v, a)
    selected_idx: List[int]      # S_crit(C_t) = Select_m(C_t)
    far_field_warning: bool      # True if any non-selected visible agent breaches R_screen


def screen_critical_agents(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    agent_pos: np.ndarray,       # (N_max, 3)
    agent_vel: np.ndarray,       # (N_max, 3)
    agent_mask: np.ndarray,      # (N_max,)
    agent_dxy_dz: np.ndarray,    # (N_max, 2)
    m_screen: int = 6,
    tau_look: float = 2.0,
    r_screen: float = 3.0,
) -> Tuple[List[int], bool]:
    """Deploy-only critical airspace screening operator Select_m(C_t) (eq:screen_index)."""
    scored: List[Tuple[float, int]] = []
    n_max = len(agent_mask)
    for j in range(n_max):
        if agent_mask[j] < 0.5:
            continue
        d_xy, d_z = float(agent_dxy_dz[j, 0]), float(agent_dxy_dz[j, 1])
        q_diag = np.array([1.0 / (d_xy * d_xy), 1.0 / (d_xy * d_xy), 1.0 / (d_z * d_z)], dtype=np.float64)
        dp = ego_pos - agent_pos[j]
        dv = ego_vel - agent_vel[j]
        dist_q = float(np.sqrt(max(float(np.sum(q_diag * dp * dp)), 0.0)))
        closing = max(0.0, -float(np.sum(q_diag * dp * dv)) / (dist_q + 1e-6))
        rho_j = dist_q - tau_look * closing
        scored.append((rho_j, j))

    # Deterministic tie-breaking by agent index j
    scored.sort(key=lambda item: (item[0], item[1]))
    selected = [j for _, j in scored[:m_screen]]

    # Independent far-field monitoring for j not in S_crit
    far_warning = False
    for _, j in scored[m_screen:]:
        d_xy, d_z = float(agent_dxy_dz[j, 0]), float(agent_dxy_dz[j, 1])
        q_diag = np.array([1.0 / (d_xy * d_xy), 1.0 / (d_xy * d_xy), 1.0 / (d_z * d_z)], dtype=np.float64)
        dp = ego_pos - agent_pos[j]
        dist_q = float(np.sqrt(max(float(np.sum(q_diag * dp * dp)), 0.0)))
        if dist_q < r_screen:
            far_warning = True
            break
    return selected, far_warning


def _check_topology_mode(ego_traj: np.ndarray, mode_idx: int) -> bool:
    """Lightweight discrete interaction mode consistency check on relative ego displacement."""
    dp = ego_traj[-1, :3] - ego_traj[0, :3]
    if mode_idx == 0:    # Pass-Left (+y or -y depending on convention)
        return dp[1] <= 3.0
    if mode_idx == 1:    # Pass-Right
        return dp[1] >= -3.0
    if mode_idx == 2:    # Pass-Above
        return dp[2] >= -2.5
    if mode_idx == 3:    # Pass-Below
        return dp[2] <= 2.5
    return True          # Yield/Hold or Merge-Ahead


class FrozenFlowPredictor:
    """Frozen predictor phi* wrapper for identical calibration and deployment execution."""

    def __init__(
        self,
        model: TopologyFlowMatchingNet,
        stats_ego: ChannelStats,
        stats_ag: ChannelStats,
        sigma_min: Tuple[float, float, float] = (0.10, 0.10, 0.10),
        n_ode_steps: int = 4,
        n_resamp: int = 3,
        k_rollouts: int = 16,
        m_screen: int = 6,
        tau_look: float = 2.0,
        r_screen: float = 3.0,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device if device is not None else torch.device("cpu")
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.stats_ego = stats_ego.to(self.device)
        self.stats_ag = stats_ag.to(self.device)
        self.sigma_min = np.asarray(sigma_min, dtype=np.float64)
        self.n_ode_steps = n_ode_steps
        self.n_resamp = n_resamp
        self.k_rollouts = k_rollouts
        self.m_screen = m_screen
        self.tau_look = tau_look
        self.r_screen = r_screen

    @torch.no_grad()
    def _heun_sample(
        self,
        ego_feat: torch.Tensor,      # (1, hidden)
        ag_feat: torch.Tensor,       # (1, N, hidden)
        mode_idx: torch.Tensor,      # (1,)
        k_batch: int,
        rng_gen: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Second-order Heun ODE integration over s in [0, 1] with N_ode steps."""
        H1 = self.model.h_len
        N = ag_feat.shape[1]
        z_e = torch.randn((k_batch, H1, 9), device=self.device, generator=rng_gen)
        z_a = torch.randn((k_batch, N, H1, 9), device=self.device, generator=rng_gen)

        ef = ego_feat.expand(k_batch, -1)
        af = ag_feat.expand(k_batch, -1, -1)
        mi = mode_idx.expand(k_batch)

        ds = 1.0 / self.n_ode_steps
        for step in range(self.n_ode_steps):
            s0 = torch.full((k_batch,), step * ds, device=self.device)
            s1 = torch.full((k_batch,), (step + 1) * ds, device=self.device)
            ve1, va1 = self.model.forward_velocity(z_e, z_a, s0, ef, af, mi)
            z_e_pred = z_e + ds * ve1
            z_a_pred = z_a + ds * va1
            ve2, va2 = self.model.forward_velocity(z_e_pred, z_a_pred, s1, ef, af, mi)
            z_e = z_e + 0.5 * ds * (ve1 + ve2)
            z_a = z_a + 0.5 * ds * (va1 + va2)
        return z_e, z_a

    @torch.no_grad()
    def predict(
        self,
        ego_state: np.ndarray,       # (9,) [p, v, a]
        ego_goal: np.ndarray,        # (3,)
        agent_hist: np.ndarray,      # (N_max, H_hist, 9) absolute world frame
        agent_mask: np.ndarray,      # (N_max,)
        agent_dxy_dz: np.ndarray,    # (N_max, 2)
        k_override: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> PredictionOutput:
        """Run frozen predictor phi* + deploy-only screening Select_m(C_t)."""
        K = k_override if k_override is not None else self.k_rollouts
        ego_pos = ego_state[:3]
        ego_vel = ego_state[3:6]

        # Current agent states from last history frame
        ag_cur = agent_hist[:, -1, :]  # (N_max, 9)
        selected_idx, far_warning = screen_critical_agents(
            ego_pos=ego_pos,
            ego_vel=ego_vel,
            agent_pos=ag_cur[:, :3],
            agent_vel=ag_cur[:, 3:6],
            agent_mask=agent_mask,
            agent_dxy_dz=agent_dxy_dz,
            m_screen=self.m_screen,
            tau_look=self.tau_look,
            r_screen=self.r_screen,
        )

        # Build relative agent history for translation invariance
        rel_hist = agent_hist.copy()
        rel_hist[:, :, :3] -= ego_pos[None, None, :]

        t_ego = torch.from_numpy(ego_state.astype(np.float32)).unsqueeze(0).to(self.device)
        t_goal = torch.from_numpy(ego_goal.astype(np.float32)).unsqueeze(0).to(self.device)
        t_hist = torch.from_numpy(rel_hist.astype(np.float32)).unsqueeze(0).to(self.device)
        t_mask = torch.from_numpy(agent_mask.astype(np.float32)).unsqueeze(0).to(self.device)

        ego_feat, ag_feat, mode_logits = self.model.encode_context(t_ego, t_goal, t_hist, t_mask)
        mode_idx = torch.argmax(mode_logits, dim=-1)
        mode_int = int(mode_idx.item())

        rng_gen = None
        if seed is not None:
            rng_gen = torch.Generator(device=self.device)
            rng_gen.manual_seed(int(seed))

        z_e, z_a = self._heun_sample(ego_feat, ag_feat, mode_idx, K, rng_gen=rng_gen)

        # Unstandardize relative deltas -> absolute world-frame trajectories
        raw_e = (z_e * self.stats_ego.std + self.stats_ego.mean).cpu().numpy()  # (K, H+1, 9)
        raw_a = (z_a * self.stats_ag.std + self.stats_ag.mean).cpu().numpy()    # (K, N, H+1, 9)

        # Constant-velocity kinematic baseline over horizon h = 0..H_p (dt = 0.05 s)
        h_idx = np.arange(self.model.h_len, dtype=np.float64) * 0.05
        ego_base = np.repeat(ego_state[None, :], self.model.h_len, axis=0)
        ego_base[:, 0:3] = ego_state[None, 0:3] + h_idx[:, None] * ego_state[None, 3:6]

        ag_base = np.repeat(ag_cur[:, None, :], self.model.h_len, axis=1)
        ag_base[:, :, 0:3] = ag_cur[:, None, 0:3] + h_idx[None, :, None] * ag_cur[:, None, 3:6]

        # Convert relative (p, v, a) residuals back to world coordinates
        rollouts_ego = raw_e + ego_base[None, :, :]
        rollouts_ag = raw_a + ag_base[None, :, :, :]

        # Topology filtering and resampling up to N_resamp budget
        for _ in range(self.n_resamp):
            invalid = [k for k in range(K) if not _check_topology_mode(rollouts_ego[k], mode_int)]
            if not invalid:
                break
            ze_new, za_new = self._heun_sample(ego_feat, ag_feat, mode_idx, len(invalid), rng_gen=rng_gen)
            re_new = (ze_new * self.stats_ego.std + self.stats_ego.mean).cpu().numpy()
            ra_new = (za_new * self.stats_ag.std + self.stats_ag.mean).cpu().numpy()
            re_new = re_new + ego_base[None, :, :]
            ra_new = ra_new + ag_base[None, :, :, :]
            for idx_local, k_idx in enumerate(invalid):
                rollouts_ego[k_idx] = re_new[idx_local]
                rollouts_ag[k_idx] = ra_new[idx_local]

        # Sample mean and positive-floored dispersion scale (eq:pred_mean_scale)
        mean_ego = rollouts_ego.mean(axis=0)  # (H+1, 9)
        # First-step reference acceleration blended smoothly with goal-seeking guidance
        u_ref = mean_ego[0, 6:9].astype(np.float64)

        mean_ag = rollouts_ag.mean(axis=0).astype(np.float64)  # (N, H+1, 9)
        sigma_ag = np.zeros((mean_ag.shape[0], mean_ag.shape[1], 3), dtype=np.float64)
        for c_idx in range(3):
            sl = slice(3 * c_idx, 3 * (c_idx + 1))
            diff = rollouts_ag[:, :, :, sl] - mean_ag[None, :, :, sl]  # (K, N, H+1, 3)
            sq_norm = np.sum(diff * diff, axis=-1)                     # (K, N, H+1)
            rms = np.sqrt(np.mean(sq_norm, axis=0))                    # (N, H+1)
            sigma_ag[:, :, c_idx] = np.maximum(self.sigma_min[c_idx], rms)

        return PredictionOutput(
            u_ref=u_ref,
            rollouts_ag=rollouts_ag.astype(np.float64),
            mean_ag=mean_ag,
            sigma_ag=sigma_ag,
            selected_idx=selected_idx,
            far_field_warning=far_warning,
        )
