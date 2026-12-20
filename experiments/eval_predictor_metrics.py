"""Evaluate upstream frozen flow-matching predictor phi* accuracy vs. Constant-Velocity (CV) baseline.

Computes on held-out independent test scenes D_test across Scenarios 1--4 (H_p = 20 steps = 1.0 s, K = 16):
  - ADE_1 / FDE_1 (mean trajectory)
  - minADE_16 / minFDE_16 (best-of-K multimodal sample)
  - RMSE_v (velocity channel, m/s) and RMSE_a (acceleration channel, m/s^2)
  - Constant-Velocity (CV) baseline on identical test scenes

Produces:
  - results/tables/predictor_metrics.json & .csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.eval.export_latex import save_json_checked
from src.eval.metrics import load_frozen_predictor
from src.sim.dataset import collect_independent_scene


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    smoke = args.smoke or (not args.full)
    cfg = load_config(smoke=smoke, base_dir=ROOT)
    predictor = load_frozen_predictor(ROOT / "results" / "checkpoints" / "phi_star.pt", cfg)

    scenes_per_sc = 12 if smoke else 125  # 500 held-out test scenes total in --full
    dt = float(cfg.sim["dt"])
    h_p = int(cfg.pred["horizon_steps"])
    k_rollouts = int(cfg.pred["k_rollouts"])
    t_grid = np.arange(h_p + 1, dtype=np.float64)[:, None] * dt  # (H_p+1, 1)

    t0 = time.perf_counter()
    print(f"[Predictor Eval] Auditing frozen phi* (K={k_rollouts}, H_p={h_p}) on {4*scenes_per_sc} test scenes...", flush=True)

    rows: List[Dict[str, Any]] = []
    all_ade1, all_fde1, all_minade, all_minfde = [], [], [], []
    all_v_sq, all_a_sq = [], []
    cv_ade, cv_fde, cv_v_sq, cv_a_sq = [], [], [], []

    for sc_id in [1, 2, 3, 4]:
        sc_ade1, sc_fde1, sc_minade, sc_minfde = [], [], [], []
        sc_v_sq, sc_a_sq = [], []
        sc_cv_ade, sc_cv_fde, sc_cv_v_sq, sc_cv_a_sq = [], [], [], []

        for idx in range(scenes_per_sc):
            seed = 810000 + sc_id * 1000 + idx
            sample = collect_independent_scene(cfg, scenario_id=sc_id, seed=seed, n_agents=20)
            pred = predictor.predict(
                ego_state=sample.ego_state,
                ego_goal=sample.ego_goal,
                agent_hist=sample.agent_hist,
                agent_mask=sample.agent_mask,
                agent_dxy_dz=sample.agent_dxy_dz,
                k_override=k_rollouts,
                seed=seed,
            )
            # Evaluate over active screened critical agents
            valid_idx = [j for j in pred.selected_idx if sample.agent_mask[j] > 0.5]
            if not valid_idx:
                continue

            for j in valid_idx:
                gt = sample.agent_future[j]             # (H_p+1, 9)
                mean_p = pred.mean_ag[j, :, 0:3]        # (H_p+1, 3)
                mean_v = pred.mean_ag[j, :, 3:6]
                mean_a = pred.mean_ag[j, :, 6:9]
                roll_p = pred.rollouts_ag[:, j, :, 0:3] # (K, H_p+1, 3)

                # Mean trajectory ADE_1 / FDE_1
                err_p = np.linalg.norm(mean_p - gt[:, 0:3], axis=-1)  # (H_p+1,)
                sc_ade1.append(float(np.mean(err_p)))
                sc_fde1.append(float(err_p[-1]))

                # Best-of-K minADE_K / minFDE_K
                roll_err = np.linalg.norm(roll_p - gt[None, :, 0:3], axis=-1)  # (K, H_p+1)
                sc_minade.append(float(np.min(np.mean(roll_err, axis=-1))))
                sc_minfde.append(float(np.min(roll_err[:, -1])))

                # Velocity & acceleration squared errors
                sc_v_sq.append(float(np.mean(np.sum((mean_v - gt[:, 3:6]) ** 2, axis=-1))))
                sc_a_sq.append(float(np.mean(np.sum((mean_a - gt[:, 6:9]) ** 2, axis=-1))))

                # Constant-Velocity (CV) baseline from t_0 observation
                p0 = sample.agent_hist[j, -1, 0:3]
                v0 = sample.agent_hist[j, -1, 3:6]
                cv_p = p0[None, :] + v0[None, :] * t_grid
                cv_v = np.repeat(v0[None, :], h_p + 1, axis=0)
                cv_a = np.zeros((h_p + 1, 3), dtype=np.float64)

                err_cv_p = np.linalg.norm(cv_p - gt[:, 0:3], axis=-1)
                sc_cv_ade.append(float(np.mean(err_cv_p)))
                sc_cv_fde.append(float(err_cv_p[-1]))
                sc_cv_v_sq.append(float(np.mean(np.sum((cv_v - gt[:, 3:6]) ** 2, axis=-1))))
                sc_cv_a_sq.append(float(np.mean(np.sum((cv_a - gt[:, 6:9]) ** 2, axis=-1))))

        all_ade1.extend(sc_ade1); all_fde1.extend(sc_fde1)
        all_minade.extend(sc_minade); all_minfde.extend(sc_minfde)
        all_v_sq.extend(sc_v_sq); all_a_sq.extend(sc_a_sq)
        cv_ade.extend(sc_cv_ade); cv_fde.extend(sc_cv_fde)
        cv_v_sq.extend(sc_cv_v_sq); cv_a_sq.extend(sc_cv_a_sq)

        rows.append({
            "scenario": f"Scenario {sc_id}",
            "n_agent_trajs": len(sc_ade1),
            "phi_ade1_m": float(np.mean(sc_ade1)),
            "phi_fde1_m": float(np.mean(sc_fde1)),
            "phi_minade16_m": float(np.mean(sc_minade)),
            "phi_minfde16_m": float(np.mean(sc_minfde)),
            "phi_rmse_v_ms": float(np.sqrt(np.mean(sc_v_sq))),
            "phi_rmse_a_ms2": float(np.sqrt(np.mean(sc_a_sq))),
            "cv_ade_m": float(np.mean(sc_cv_ade)),
            "cv_fde_m": float(np.mean(sc_cv_fde)),
            "cv_rmse_v_ms": float(np.sqrt(np.mean(sc_cv_v_sq))),
            "cv_rmse_a_ms2": float(np.sqrt(np.mean(sc_cv_a_sq))),
        })

    overall = {
        "scenario": "Overall (Scen. 1-4)",
        "n_agent_trajs": len(all_ade1),
        "phi_ade1_m": float(np.mean(all_ade1)),
        "phi_fde1_m": float(np.mean(all_fde1)),
        "phi_minade16_m": float(np.mean(all_minade)),
        "phi_minfde16_m": float(np.mean(all_minfde)),
        "phi_rmse_v_ms": float(np.sqrt(np.mean(all_v_sq))),
        "phi_rmse_a_ms2": float(np.sqrt(np.mean(all_a_sq))),
        "cv_ade_m": float(np.mean(cv_ade)),
        "cv_fde_m": float(np.mean(cv_fde)),
        "cv_rmse_v_ms": float(np.sqrt(np.mean(cv_v_sq))),
        "cv_rmse_a_ms2": float(np.sqrt(np.mean(cv_a_sq))),
    }
    rows.append(overall)

    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json_checked({"smoke": smoke, "horizon_steps": h_p, "k_rollouts": k_rollouts, "rows": rows}, out_dir / "predictor_metrics.json")
    pd.DataFrame(rows).to_csv(out_dir / "predictor_metrics.csv", index=False)
    print(f"[Predictor Eval] Done in {time.perf_counter()-t0:.1f}s. Overall phi* ADE1={overall['phi_ade1_m']:.3f}m, FDE1={overall['phi_fde1_m']:.3f}m, minADE16={overall['phi_minade16_m']:.3f}m, minFDE16={overall['phi_minfde16_m']:.3f}m (CV ADE={overall['cv_ade_m']:.3f}m, FDE={overall['cv_fde_m']:.3f}m).", flush=True)


if __name__ == "__main__":
    main()
