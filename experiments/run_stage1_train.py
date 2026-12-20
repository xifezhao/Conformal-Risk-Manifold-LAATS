"""Stage 1: Generate independent D_train, train and freeze Flow-Matching predictor phi*.

Usage:
  python -m experiments.run_stage1_train --smoke
  python -m experiments.run_stage1_train --full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.eval.export_latex import save_json_checked
from src.predictor.flow_matching import TopologyFlowMatchingNet, compute_cfm_loss
from src.sim.dataset import generate_scene_dataset


def build_training_tensors(samples, cfg):
    """Convert SceneSample list into relative standardized training tensors."""
    ego_states = np.stack([s.ego_state for s in samples], axis=0).astype(np.float32)
    ego_goals = np.stack([s.ego_goal for s in samples], axis=0).astype(np.float32)
    agent_hists = np.stack([s.agent_hist for s in samples], axis=0).astype(np.float32)
    agent_masks = np.stack([s.agent_mask for s in samples], axis=0).astype(np.float32)
    modes = np.array([s.mode_label for s in samples], dtype=np.int64)

    # Relative agent history w.r.t ego current position
    agent_hists_rel = agent_hists.copy()
    agent_hists_rel[:, :, :, :3] -= ego_states[:, None, None, :3]

    # Target futures relative to constant-velocity kinematic baseline from observed (p, v, a) at t_k
    dt = float(cfg.sim["dt"])
    ego_fut = np.stack([s.ego_future for s in samples], axis=0).astype(np.float32)
    h_idx = np.arange(ego_fut.shape[1], dtype=np.float32) * dt  # (H_p+1,)

    ego_base = np.repeat(ego_states[:, None, :], ego_fut.shape[1], axis=1)
    ego_base[:, :, 0:3] = ego_states[:, None, 0:3] + h_idx[None, :, None] * ego_states[:, None, 3:6]
    ego_fut_rel = ego_fut - ego_base

    ag_fut = np.stack([s.agent_future for s in samples], axis=0).astype(np.float32)
    ag_cur = agent_hists[:, :, -1, :]  # (B, N, 9)
    ag_base = np.repeat(ag_cur[:, :, None, :], ag_fut.shape[2], axis=2)
    ag_base[:, :, :, 0:3] = ag_cur[:, :, None, 0:3] + h_idx[None, None, :, None] * ag_cur[:, :, None, 3:6]
    ag_fut_rel = ag_fut - ag_base

    # Per-horizon, per-channel standardization statistics: (H_p+1, 9)
    ego_mean = ego_fut_rel.mean(axis=0)
    ego_std = np.maximum(ego_fut_rel.std(axis=0), 0.10)

    valid_ag = ag_fut_rel[agent_masks > 0.5]  # (M_valid, H_p+1, 9)
    ag_mean = valid_ag.mean(axis=0) if len(valid_ag) > 0 else np.zeros((ego_fut_rel.shape[1], 9), dtype=np.float32)
    ag_std = np.maximum(valid_ag.std(axis=0), 0.10) if len(valid_ag) > 0 else np.ones((ego_fut_rel.shape[1], 9), dtype=np.float32)

    z_ego = (ego_fut_rel - ego_mean[None, :, :]) / ego_std[None, :, :]
    z_ag = (ag_fut_rel - ag_mean[None, None, :, :]) / ag_std[None, None, :, :]

    return (
        ego_states, ego_goals, agent_hists_rel, agent_masks, z_ego, z_ag, modes,
        ego_mean, ego_std, ag_mean, ag_std,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run fast local smoke configuration")
    parser.add_argument("--full", action="store_true", help="Run full paper configuration")
    parser.add_argument("--force", action="store_true", help="Overwrite existing frozen checkpoint")
    args = parser.parse_args()

    smoke = args.smoke or (not args.full)
    cfg = load_config(smoke=smoke, base_dir=ROOT)
    ckpt_dir = ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "phi_star.pt"

    if ckpt_path.exists() and not args.force:
        print(f"[Stage 1] Frozen checkpoint already exists at {ckpt_path}; skipping (use --force to retrain).")
        return

    t_start = time.perf_counter()
    torch.manual_seed(2026)
    np.random.seed(2026)

    pcfg = cfg.pred
    n_train = int(pcfg["train_scenes"])
    print(f"[Stage 1] Generating {n_train} strictly independent training scenes (smoke={smoke})...")
    train_samples = generate_scene_dataset(cfg, n_scenes=n_train, base_seed=100000, scenarios=(1, 2, 4))

    (
        ego_states, ego_goals, ag_hists_rel, ag_masks, z_ego, z_ag, modes,
        ego_mean, ego_std, ag_mean, ag_std,
    ) = build_training_tensors(train_samples, cfg)

    dataset = TensorDataset(
        torch.from_numpy(ego_states),
        torch.from_numpy(ego_goals),
        torch.from_numpy(ag_hists_rel),
        torch.from_numpy(ag_masks),
        torch.from_numpy(z_ego),
        torch.from_numpy(z_ag),
        torch.from_numpy(modes),
    )
    loader = DataLoader(dataset, batch_size=int(pcfg["batch_size"]), shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 1] Training TopologyFlowMatchingNet on device={device} for {pcfg['train_epochs']} epochs...")
    model = TopologyFlowMatchingNet(
        horizon_steps=int(pcfg["horizon_steps"]),
        history_steps=int(pcfg["history_steps"]),
        hidden_dim=int(pcfg["hidden_dim"]),
        num_heads=int(pcfg["num_heads"]),
        num_layers=int(pcfg["num_layers"]),
        n_modes=int(pcfg["n_modes"]),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(pcfg["lr"]), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(pcfg["train_epochs"]))

    history = []
    for epoch in range(1, int(pcfg["train_epochs"]) + 1):
        model.train()
        ep_losses = []
        for batch in loader:
            b_es, b_eg, b_ah, b_am, b_ze, b_za, b_m = [x.to(device) for x in batch]
            optimizer.zero_grad()
            loss, metrics = compute_cfm_loss(
                model, b_es, b_eg, b_ah, b_am, b_ze, b_za, b_m,
                w_ego=tuple(pcfg["w_ego"]),
                w_ag=tuple(pcfg["w_ag"]),
                lambda_top=float(pcfg["lambda_top"]),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_losses.append(metrics["loss_total"])
        scheduler.step()
        mean_loss = float(np.mean(ep_losses))
        history.append({"epoch": epoch, "loss": mean_loss})
        if epoch == 1 or epoch % max(1, int(pcfg["train_epochs"]) // 5) == 0 or epoch == int(pcfg["train_epochs"]):
            print(f"  Epoch {epoch:02d}/{pcfg['train_epochs']} | CFM loss = {mean_loss:.4f}")

    # Permanently freeze parameters at phi*
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "model_cfg": {
                "horizon_steps": int(pcfg["horizon_steps"]),
                "history_steps": int(pcfg["history_steps"]),
                "hidden_dim": int(pcfg["hidden_dim"]),
                "num_heads": int(pcfg["num_heads"]),
                "num_layers": int(pcfg["num_layers"]),
                "n_modes": int(pcfg["n_modes"]),
            },
            "stats_ego_mean": ego_mean,
            "stats_ego_std": ego_std,
            "stats_ag_mean": ag_mean,
            "stats_ag_std": ag_std,
            "smoke": smoke,
            "train_scenes": n_train,
        },
        ckpt_path,
    )
    elapsed = time.perf_counter() - t_start
    save_json_checked(
        {"device": str(device), "smoke": smoke, "elapsed_s": elapsed, "history": history},
        ckpt_dir / "stage1_train_log.json",
    )
    print(f"[Stage 1] Saved frozen phi* to {ckpt_path} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
