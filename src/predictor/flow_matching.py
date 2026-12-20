"""Permutation-equivariant topology-conditioned Flow-Matching trajectory predictor.

Aligned with Section 4.1 (eq:cfm_loss):
  - Channel-standardized joint (p, v, a) trajectory representation relative to anchor state.
  - Index-free Set Self-Attention across agents (permutation-equivariant).
  - Discrete topology-conditioned interaction mode head (|T| = 6).
  - Strictly masked-mean conditional flow-matching loss + cross-entropy mode loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ChannelStats:
    """Per-channel standardization statistics (mean, std) for relative (p, v, a)."""

    mean: torch.Tensor   # (9,)
    std: torch.Tensor    # (9,)

    def to(self, device: torch.device) -> "ChannelStats":
        return ChannelStats(mean=self.mean.to(device), std=self.std.to(device))


class TopologyFlowMatchingNet(nn.Module):
    """Lightweight, real-time (<3 ms) permutation-equivariant Flow-Matching predictor."""

    def __init__(
        self,
        horizon_steps: int = 20,
        history_steps: int = 10,
        hidden_dim: int = 96,
        num_heads: int = 4,
        num_layers: int = 2,
        n_modes: int = 6,
    ) -> None:
        super().__init__()
        self.horizon_steps = horizon_steps
        self.history_steps = history_steps
        self.h_len = horizon_steps + 1
        self.hidden_dim = hidden_dim
        self.n_modes = n_modes

        # Encode agent history (H_hist * 9) and ego context (9 + 3 goal)
        self.ego_enc = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.agent_hist_enc = nn.Sequential(
            nn.Linear(history_steps * 9, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Index-free set self-attention layers (permutation-equivariant across agents)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_attn = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        # Discrete interaction mode head p_phi(m_top | C_t)
        self.mode_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, n_modes),
        )
        self.mode_emb = nn.Embedding(n_modes, hidden_dim)

        # Time embedding for flow parameter s in [0, 1]
        self.time_mlp = nn.Sequential(
            nn.Linear(16, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Trajectory state encoder & velocity-field head (shared across agents for equivariance)
        traj_dim = self.h_len * 9
        self.ego_vel_head = nn.Sequential(
            nn.Linear(traj_dim + hidden_dim * 3, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, traj_dim),
        )
        self.agent_vel_head = nn.Sequential(
            nn.Linear(traj_dim + hidden_dim * 3, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, traj_dim),
        )

    @staticmethod
    def _sinusoidal_time(s: torch.Tensor) -> torch.Tensor:
        # s: (B,) -> (B, 16)
        freqs = torch.arange(8, device=s.device, dtype=s.dtype) * (np.pi / 4.0)
        angles = s[:, None] * freqs[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def encode_context(
        self,
        ego_state: torch.Tensor,     # (B, 9)
        ego_goal: torch.Tensor,      # (B, 3)
        agent_hist: torch.Tensor,    # (B, N, H_hist, 9) relative to ego_pos
        agent_mask: torch.Tensor,    # (B, N) float in {0, 1}
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (ego_feat, agent_feat, mode_logits)."""
        B, N, H, D = agent_hist.shape
        ego_in = torch.cat([ego_state[:, 3:9], ego_goal - ego_state[:, :3], ego_state[:, :3] / 100.0], dim=-1)
        ego_tok = self.ego_enc(ego_in).unsqueeze(1)  # (B, 1, hidden)

        ag_flat = agent_hist.reshape(B, N, H * D)
        ag_tok = self.agent_hist_enc(ag_flat) * agent_mask.unsqueeze(-1)  # (B, N, hidden)

        tokens = torch.cat([ego_tok, ag_tok], dim=1)  # (B, 1+N, hidden)
        # key_padding_mask: True means ignored
        pad_mask = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=agent_mask.device), agent_mask < 0.5],
            dim=1,
        )
        encoded = self.set_attn(tokens, src_key_padding_mask=pad_mask)
        ego_feat = encoded[:, 0, :]       # (B, hidden)
        ag_feat = encoded[:, 1:, :]       # (B, N, hidden)
        mode_logits = self.mode_head(ego_feat)
        return ego_feat, ag_feat, mode_logits

    def forward_velocity(
        self,
        z_ego_s: torch.Tensor,       # (B, H+1, 9)
        z_ag_s: torch.Tensor,        # (B, N, H+1, 9)
        s: torch.Tensor,             # (B,)
        ego_feat: torch.Tensor,      # (B, hidden)
        ag_feat: torch.Tensor,       # (B, N, hidden)
        mode_idx: torch.Tensor,      # (B,) long
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, H1, D = z_ag_s.shape
        t_emb = self.time_mlp(self._sinusoidal_time(s))   # (B, hidden)
        m_emb = self.mode_emb(mode_idx)                   # (B, hidden)

        ego_in = torch.cat([z_ego_s.reshape(B, H1 * D), ego_feat, t_emb, m_emb], dim=-1)
        v_ego = self.ego_vel_head(ego_in).reshape(B, H1, D)

        t_exp = t_emb.unsqueeze(1).expand(B, N, -1)
        m_exp = m_emb.unsqueeze(1).expand(B, N, -1)
        ag_in = torch.cat([z_ag_s.reshape(B, N, H1 * D), ag_feat, t_exp, m_exp], dim=-1)
        v_ag = self.agent_vel_head(ag_in).reshape(B, N, H1, D)
        return v_ego, v_ag


def compute_cfm_loss(
    model: TopologyFlowMatchingNet,
    ego_state: torch.Tensor,
    ego_goal: torch.Tensor,
    agent_hist: torch.Tensor,
    agent_mask: torch.Tensor,
    z_ego_1: torch.Tensor,
    z_ag_1: torch.Tensor,
    mode_target: torch.Tensor,
    w_ego: Tuple[float, float, float] = (1.0, 0.8, 0.5),
    w_ag: Tuple[float, float, float] = (1.0, 0.8, 0.5),
    lambda_top: float = 0.2,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Strictly masked-mean conditional flow-matching loss eq:cfm_loss."""
    B, N, H1, _ = z_ag_1.shape
    device = z_ag_1.device

    s = torch.rand(B, device=device)
    z_ego_0 = torch.randn_like(z_ego_1)
    z_ag_0 = torch.randn_like(z_ag_1)

    s_ego = s[:, None, None]
    s_ag = s[:, None, None, None]
    z_ego_s = (1.0 - s_ego) * z_ego_0 + s_ego * z_ego_1
    z_ag_s = (1.0 - s_ag) * z_ag_0 + s_ag * z_ag_1

    v_ego_star = z_ego_1 - z_ego_0
    v_ag_star = z_ag_1 - z_ag_0

    ego_feat, ag_feat, mode_logits = model.encode_context(ego_state, ego_goal, agent_hist, agent_mask)
    v_ego_pred, v_ag_pred = model.forward_velocity(z_ego_s, z_ag_s, s, ego_feat, ag_feat, mode_target)

    # Channel-weighted masked mean over (p, v, a)
    loss_ego = torch.tensor(0.0, device=device)
    loss_ag = torch.tensor(0.0, device=device)
    denom_ag = (agent_mask.sum() * H1 + 1e-6) * 3.0
    mask_exp = agent_mask[:, :, None, None]

    for c_idx in range(3):
        sl = slice(3 * c_idx, 3 * (c_idx + 1))
        diff_e = (v_ego_pred[..., sl] - v_ego_star[..., sl]) ** 2
        loss_ego = loss_ego + (w_ego[c_idx] / (H1 * 3.0)) * diff_e.sum(dim=(1, 2)).mean()

        diff_a = ((v_ag_pred[..., sl] - v_ag_star[..., sl]) ** 2) * mask_exp
        loss_ag = loss_ag + w_ag[c_idx] * (diff_a.sum() / denom_ag)

    loss_top = F.cross_entropy(mode_logits, mode_target)
    total = loss_ego + loss_ag + lambda_top * loss_top
    metrics = {
        "loss_total": float(total.item()),
        "loss_ego": float(loss_ego.item()),
        "loss_ag": float(loss_ag.item()),
        "loss_top": float(loss_top.item()),
    }
    return total, metrics
