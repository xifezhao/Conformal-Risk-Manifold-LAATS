"""Stage 3b: Safety--Throughput Pareto sweep & Theorem 5 marginal false-verification audit.

Produces:
  - results/figures/fig2_pareto.json & .csv  (aligned with fig:pareto)
"""

from __future__ import annotations

import argparse
import json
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
from src.control.controllers import ControllerFlags
from src.eval.export_latex import save_json_checked
from src.eval.metrics import load_frozen_predictor, run_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    smoke = args.smoke or (not args.full)
    cfg = load_config(smoke=smoke, base_dir=ROOT)
    predictor = load_frozen_predictor(ROOT / "results" / "checkpoints" / "phi_star.pt", cfg)

    with open(ROOT / "results" / "checkpoints" / "conformal_quantiles.json", "r", encoding="utf-8") as f:
        q_map = json.load(f)["quantiles_variant_D"]

    alphas = [float(a) for a in cfg.conf["alpha_sweep"]]
    n_seeds = int(cfg.conf["n_seeds"])
    n_ep = max(2, int(cfg.exp["episodes_per_scenario"]) // 2)

    raw_dir = ROOT / "results" / "raw" / "pareto"
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[Stage 3b] Running Pareto sweep over alpha/eps = {alphas}...")

    mode1_pts: List[Dict[str, float]] = []
    mode2_pts: List[Dict[str, float]] = []

    for alpha in alphas:
        a_key = f"{alpha:.2f}"
        q_val = float(q_map.get(a_key, 2.0))

        for mode_name, flags in [
            ("proposed_mode1", ControllerFlags(method="proposed_mode1", q_conformal=q_val)),
            ("cvar_mode2", ControllerFlags(method="cvar_mode2", eps_cvar=alpha)),
        ]:
            ckpt = raw_dir / f"{mode_name}_a{a_key}.json"
            if ckpt.exists():
                with open(ckpt, "r", encoding="utf-8") as f:
                    pt = json.load(f)
            else:
                tp_list, risk_list, fv_list = [], [], []
                for s_idx in range(n_seeds):
                    s_tp, s_risk, s_fv = [], [], []
                    for sc_id in (1, 2):
                        for ep in range(n_ep):
                            rec = run_episode(cfg, flags, predictor, sc_id, 400000 + sc_id * 1000 + s_idx * 50 + ep, n_agents=20)
                            s_tp.append(rec["throughput_ac_h"])
                            s_risk.append(rec["downwash_viol_pct"])
                            s_fv.append(rec["false_verified_pct"] / 100.0)
                    tp_list.append(float(np.mean(s_tp)))
                    risk_list.append(float(np.mean(s_risk)))
                    fv_list.append(float(np.mean(s_fv)))
                pt = {
                    "alpha": alpha,
                    "q_val": q_val if mode_name == "proposed_mode1" else 0.0,
                    "throughput_mean": float(np.mean(tp_list)),
                    "throughput_std": float(np.std(tp_list)),
                    "risk_pct_mean": float(np.mean(risk_list)),
                    "risk_pct_std": float(np.std(risk_list)),
                    "false_ver_mean": float(np.mean(fv_list)),
                    "false_ver_std": float(np.std(fv_list)),
                    "thm5_budget": alpha + 0.02,  # alpha_cal + alpha_wind + alpha_dyn (0.02)
                }
                save_json_checked(pt, ckpt)
            if mode_name == "proposed_mode1":
                mode1_pts.append(pt)
            else:
                mode2_pts.append(pt)

    # Single-point references (worst_case_reach, nominal_hocbf, unfiltered)
    refs: Dict[str, Dict[str, float]] = {}
    for m_name in ("worst_case_reach", "nominal_hocbf", "unfiltered"):
        ckpt = raw_dir / f"ref_{m_name}.json"
        if ckpt.exists():
            with open(ckpt, "r", encoding="utf-8") as f:
                refs[m_name] = json.load(f)
        else:
            flags = ControllerFlags(method=m_name)
            tp_l, rk_l = [], []
            for s_idx in range(n_seeds):
                for sc_id in (1, 2):
                    for ep in range(n_ep):
                        rec = run_episode(cfg, flags, predictor, sc_id, 400000 + sc_id * 1000 + s_idx * 50 + ep, n_agents=20)
                        tp_l.append(rec["throughput_ac_h"])
                        rk_l.append(rec["downwash_viol_pct"])
            refs[m_name] = {
                "throughput_mean": float(np.mean(tp_l)),
                "risk_pct_mean": float(np.mean(rk_l)),
            }
            save_json_checked(refs[m_name], ckpt)

    out_fig = ROOT / "results" / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    save_json_checked(
        {"smoke": smoke, "mode1": mode1_pts, "mode2": mode2_pts, "references": refs},
        out_fig / "fig2_pareto.json",
    )
    pd.DataFrame(mode1_pts).to_csv(out_fig / "fig2_pareto_mode1.csv", index=False)
    print(f"[Stage 3b] Done in {time.perf_counter() - t0:.1f}s. Saved Fig. 2 data.")


if __name__ == "__main__":
    main()
