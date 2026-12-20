"""Stage 3a: Multi-seed operational benchmark across Scenarios 1--4 & 5 controllers + Fig. 3 traces.

Produces:
  - results/tables/table5_main_benchmark.json & .csv  (aligned with tab:main_benchmark)
  - results/figures/fig3_case_studies.json            (aligned with fig:case_studies)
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
from src.eval.metrics import aggregate_seed_metrics, load_frozen_predictor, run_episode


def _load_q_default(root: Path, alpha_str: str = "0.05") -> float:
    q_path = root / "results" / "checkpoints" / "conformal_quantiles.json"
    with open(q_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return float(data["quantiles_variant_D"].get(alpha_str, 2.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    smoke = args.smoke or (not args.full)
    cfg = load_config(smoke=smoke, base_dir=ROOT)
    predictor = load_frozen_predictor(ROOT / "results" / "checkpoints" / "phi_star.pt", cfg)
    q_005 = _load_q_default(ROOT, "0.05")

    n_seeds = int(cfg.conf["n_seeds"])
    n_ep = int(cfg.exp["episodes_per_scenario"])
    methods = [
        ("unfiltered", ControllerFlags(method="unfiltered")),
        ("nominal_hocbf", ControllerFlags(method="nominal_hocbf")),
        ("worst_case_reach", ControllerFlags(method="worst_case_reach")),
        ("cvar_mode2", ControllerFlags(method="cvar_mode2", eps_cvar=0.05)),
        ("proposed_mode1", ControllerFlags(method="proposed_mode1", q_conformal=q_005)),
    ]

    raw_dir = ROOT / "results" / "raw" / "benchmark"
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[Stage 3a] Running main benchmark (5 methods x 4 scenarios x {n_seeds} seeds x {n_ep} eps)...")

    all_records: Dict[str, List[Dict[str, Any]]] = {m[0]: [] for m in methods}
    metric_keys = [
        "collision_pct", "downwash_viol_pct", "aero_viol_pct",
        "throughput_ac_h", "delay_s", "rms_jerk", "ver_pct", "deg_pct", "mrm_pct",
    ]

    for m_name, flags in methods:
        for sc_id in (1, 2, 3, 4):
            for seed_idx in range(n_seeds):
                ckpt_file = raw_dir / f"{m_name}_sc{sc_id}_seed{seed_idx}.json"
                if ckpt_file.exists():
                    with open(ckpt_file, "r", encoding="utf-8") as f:
                        ep_recs = json.load(f)
                else:
                    ep_recs = []
                    for ep in range(n_ep):
                        ep_seed = 200000 + sc_id * 10000 + seed_idx * 100 + ep
                        rec = run_episode(cfg, flags, predictor, sc_id, ep_seed, n_agents=20)
                        rec["seed_group"] = seed_idx
                        # Drop large per-step timing arrays from raw benchmark checkpoint
                        for tk in ("t_pred_ms", "t_tube_ms", "t_qp_ms", "t_cert_ms"):
                            rec.pop(tk, None)
                        ep_recs.append(rec)
                    save_json_checked(ep_recs, ckpt_file)
                all_records[m_name].extend(ep_recs)

    table_rows = []
    for m_name, _ in methods:
        agg = aggregate_seed_metrics(all_records[m_name], metric_keys)
        row = {"method": m_name}
        for k in metric_keys:
            row[f"{k}_mean"] = agg[k]["mean"]
            row[f"{k}_std"] = agg[k]["std"]
        table_rows.append(row)

    out_table = ROOT / "results" / "tables"
    out_table.mkdir(parents=True, exist_ok=True)
    save_json_checked({"smoke": smoke, "q_005": q_005, "rows": table_rows}, out_table / "table5_main_benchmark.json")
    pd.DataFrame(table_rows).to_csv(out_table / "table5_main_benchmark.csv", index=False)

    # Record qualitative 3D trajectory snapshots for Fig. 3 (Scenario 2 W*=1.0s & Scenario 3)
    fig3_data: Dict[str, Any] = {}
    for label, sc_id, gust_ov in [("scenario2_occlusion", 2, None), ("scenario3_wind_shear", 3, 2.4)]:
        fig3_data[label] = {}
        for m_name, flags in [
            ("proposed_mode1", ControllerFlags(method="proposed_mode1", q_conformal=q_005)),
            ("nominal_hocbf", ControllerFlags(method="nominal_hocbf")),
        ]:
            rec = run_episode(
                cfg, flags, predictor, scenario_id=sc_id, seed=314159 + sc_id,
                n_agents=12, gust_peak_override=gust_ov, occlusion_window=1.0, record_trace=True,
            )
            fig3_data[label][m_name] = rec["trace"]

    out_fig = ROOT / "results" / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    save_json_checked(fig3_data, out_fig / "fig3_case_studies.json")
    print(f"[Stage 3a] Done in {time.perf_counter() - t0:.1f}s. Saved Table 5 & Fig. 3 data.")


if __name__ == "__main__":
    main()
