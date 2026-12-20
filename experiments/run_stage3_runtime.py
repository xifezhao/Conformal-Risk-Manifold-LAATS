"""Stage 3e: End-to-end single-aircraft (batch=1) onboard wall-clock latency profiling.

Produces:
  - results/tables/table7_runtime_breakdown.json & .csv  (aligned with tab:runtime_breakdown)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.control.controllers import ControllerFlags
from src.eval.export_latex import save_json_checked
from src.eval.metrics import load_frozen_predictor, run_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--out-prefix", type=str, default="table7_runtime_breakdown")
    args = parser.parse_args()

    smoke = args.smoke or (not args.full)
    cfg = load_config(smoke=smoke, base_dir=ROOT)
    predictor = load_frozen_predictor(ROOT / "results" / "checkpoints" / "phi_star.pt", cfg)
    with open(ROOT / "results" / "checkpoints" / "conformal_quantiles.json", "r", encoding="utf-8") as f:
        q_005 = float(json.load(f)["quantiles_variant_D"].get("0.05", 2.0))

    target_steps = int(cfg.exp["runtime_steps"])
    configs = [
        ("mode1_N10", ControllerFlags(method="proposed_mode1", q_conformal=q_005), 10),
        ("mode1_N20", ControllerFlags(method="proposed_mode1", q_conformal=q_005), 20),
        ("mode1_N30", ControllerFlags(method="proposed_mode1", q_conformal=q_005), 30),
        ("mode1_N50", ControllerFlags(method="proposed_mode1", q_conformal=q_005), 50),
        ("mode2_K16_N30", ControllerFlags(method="cvar_mode2", eps_cvar=0.05, k_rollouts_override=16), 30),
        ("mode2_K32_N30", ControllerFlags(method="cvar_mode2", eps_cvar=0.05, k_rollouts_override=32), 30),
    ]

    hw_info = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only",
        "qp_solver": "OSQP",
    }
    print(f"[Stage 3e] Profiling latency on {hw_info['gpu_name']} ({hw_info['processor']}), target_steps={target_steps}...")
    t0 = time.perf_counter()

    # Warm-up pass
    run_episode(cfg, configs[0][1], predictor, scenario_id=1, seed=999001, n_agents=10)

    rows: List[Dict[str, object]] = []
    for name, flags, n_ag in configs:
        t_pred, t_tube, t_qp, t_cert = [], [], [], []
        c_states: List[str] = []
        ep_idx = 0
        while len(t_pred) < target_steps:
            rec = run_episode(cfg, flags, predictor, scenario_id=1, seed=950000 + n_ag * 100 + ep_idx, n_agents=n_ag)
            t_pred.extend(rec["t_pred_ms"])
            t_tube.extend(rec["t_tube_ms"])
            t_qp.extend(rec["t_qp_ms"])
            t_cert.extend(rec["t_cert_ms"])
            c_states.extend(rec["cert_states"])
            ep_idx += 1

        a_pred = np.asarray(t_pred[:target_steps], dtype=np.float64)
        a_tube = np.asarray(t_tube[:target_steps], dtype=np.float64)
        a_qp = np.asarray(t_qp[:target_steps], dtype=np.float64)
        a_cert = np.asarray(t_cert[:target_steps], dtype=np.float64)
        a_tot = a_pred + a_tube + a_qp + a_cert
        s_arr = np.asarray(c_states[:target_steps])
        is_mrm = (s_arr == "SAFETY_UNVERIFIED")
        is_nom = ~is_mrm

        nom_cert = a_cert[is_nom]
        mrm_cert = a_cert[is_mrm]

        rows.append(
            {
                "config": name,
                "n_agents": n_ag,
                "t_pred_p50_ms": float(np.median(a_pred)),
                "t_tube_p50_ms": float(np.median(a_tube)),
                "t_qp_p50_ms": float(np.median(a_qp)),
                "t_cert_p50_ms": float(np.median(a_cert)),
                "t_cert_nom_mean_ms": float(np.mean(nom_cert)) if nom_cert.size else 0.0,
                "t_cert_nom_std_ms": float(np.std(nom_cert)) if nom_cert.size else 0.0,
                "t_cert_nom_p50_ms": float(np.median(nom_cert)) if nom_cert.size else 0.0,
                "t_cert_mrm_mean_ms": float(np.mean(mrm_cert)) if mrm_cert.size else 0.0,
                "t_cert_mrm_std_ms": float(np.std(mrm_cert)) if mrm_cert.size else 0.0,
                "t_cert_mrm_p50_ms": float(np.median(mrm_cert)) if mrm_cert.size else 0.0,
                "mrm_step_share_pct": float(100.0 * np.mean(is_mrm)),
                "total_p50_ms": float(np.percentile(a_tot, 50)),
                "total_p95_ms": float(np.percentile(a_tot, 95)),
                "total_p99_ms": float(np.percentile(a_tot, 99)),
                "timeout_20hz_pct": float(100.0 * np.mean(a_tot > 50.0)),
                "timeout_50hz_pct": float(100.0 * np.mean(a_tot > 20.0)),
            }
        )

    out_table = ROOT / "results" / "tables"
    out_table.mkdir(parents=True, exist_ok=True)
    save_json_checked({"smoke": smoke, "hardware": hw_info, "rows": rows}, out_table / f"{args.out_prefix}.json")
    pd.DataFrame(rows).to_csv(out_table / f"{args.out_prefix}.csv", index=False)
    print(f"[Stage 3e] Done in {time.perf_counter() - t0:.1f}s. Saved {args.out_prefix}.")


if __name__ == "__main__":
    main()
