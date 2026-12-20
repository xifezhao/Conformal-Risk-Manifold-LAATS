"""Stage 3d: Leave-one-out component ablation study across Scenarios 1--4.

Produces:
  - results/tables/table6_component_ablation.json & .csv  (aligned with tab:component_ablation)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.control.controllers import ControllerFlags
from src.eval.export_latex import save_json_checked
from src.eval.metrics import aggregate_seed_metrics, load_frozen_predictor, run_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    smoke = args.smoke or (not args.full)
    cfg = load_config(smoke=smoke, base_dir=ROOT)
    predictor = load_frozen_predictor(ROOT / "results" / "checkpoints" / "phi_star.pt", cfg)
    with open(ROOT / "results" / "checkpoints" / "conformal_quantiles.json", "r", encoding="utf-8") as f:
        q_005 = float(json.load(f)["quantiles_variant_D"].get("0.05", 2.0))

    variants = [
        ("full_mode1", ControllerFlags(method="proposed_mode1", q_conformal=q_005)),
        ("wo_drag", ControllerFlags(method="proposed_mode1", q_conformal=q_005, compensate_drag=False)),
        ("wo_pontryagin_wind", ControllerFlags(method="proposed_mode1", q_conformal=q_005, pontryagin_wind=False)),
        ("wo_conformal_margin", ControllerFlags(method="proposed_mode1", q_conformal=q_005, use_conformal_margin=False)),
        ("wo_occlusion_tube", ControllerFlags(method="proposed_mode1", q_conformal=q_005, use_occlusion_tube=False)),
        ("wo_level2_mrm", ControllerFlags(method="proposed_mode1", q_conformal=q_005, use_level2_and_mrm=False)),
    ]

    n_seeds = int(cfg.conf["n_seeds"])
    n_ep = int(cfg.exp["episodes_per_scenario"])
    raw_dir = ROOT / "results" / "raw" / "ablation"
    bench_raw_dir = ROOT / "results" / "raw" / "benchmark"
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[Stage 3d] Running leave-one-out component ablation ({len(variants)} variants, unified benchmark seeds)...")

    metric_keys = ["collision_pct", "downwash_viol_pct", "aero_viol_pct", "throughput_ac_h", "infeas_fallback_pct"]
    rows = []

    for v_name, flags in variants:
        recs: List[Dict[str, Any]] = []
        for sc_id in (1, 2, 3, 4):
            for s_idx in range(n_seeds):
                bench_ckpt = bench_raw_dir / f"proposed_mode1_sc{sc_id}_seed{s_idx}.json"
                ckpt = raw_dir / f"{v_name}_sc{sc_id}_seed{s_idx}.json"
                if v_name == "full_mode1" and bench_ckpt.exists():
                    with open(bench_ckpt, "r", encoding="utf-8") as f:
                        ep_recs = json.load(f)
                elif ckpt.exists():
                    with open(ckpt, "r", encoding="utf-8") as f:
                        ep_recs = json.load(f)
                else:
                    ep_recs = []
                    for ep in range(n_ep):
                        ep_seed = 200000 + sc_id * 10000 + s_idx * 100 + ep
                        rec = run_episode(cfg, flags, predictor, sc_id, ep_seed, n_agents=20)
                        rec["seed_group"] = s_idx
                        for tk in ("t_pred_ms", "t_tube_ms", "t_qp_ms", "t_cert_ms"):
                            rec.pop(tk, None)
                        ep_recs.append(rec)
                    save_json_checked(ep_recs, ckpt)
                recs.extend(ep_recs)
        agg = aggregate_seed_metrics(recs, metric_keys)
        row = {"variant": v_name}
        for k in metric_keys:
            row[f"{k}_mean"] = agg[k]["mean"]
            row[f"{k}_std"] = agg[k]["std"]
        rows.append(row)

    out_table = ROOT / "results" / "tables"
    out_table.mkdir(parents=True, exist_ok=True)
    save_json_checked({"smoke": smoke, "rows": rows}, out_table / "table6_component_ablation.json")
    pd.DataFrame(rows).to_csv(out_table / "table6_component_ablation.csv", index=False)
    print(f"[Stage 3d] Done in {time.perf_counter() - t0:.1f}s. Saved Table 6.")


if __name__ == "__main__":
    main()
