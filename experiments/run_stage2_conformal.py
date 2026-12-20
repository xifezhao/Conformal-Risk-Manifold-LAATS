"""Stage 2: Post-training independent Split-Conformal calibration & Variants A--D ablation.

Produces:
  - results/checkpoints/conformal_quantiles.json  (q_{1-alpha_cal} for all alpha_cal in sweep)
  - results/tables/table4_conformal_ablation.json & .csv  (aligned with tab:conformal_ablation)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.conformal.split_conformal import (
    InterpolationRemainders,
    audit_continuous_full_state_coverage,
    calibrate_predictor,
)
from src.eval.export_latex import save_json_checked
from src.eval.metrics import load_frozen_predictor
from src.sim.dataset import generate_scene_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    smoke = args.smoke or (not args.full)
    cfg = load_config(smoke=smoke, base_dir=ROOT)
    ckpt_path = ROOT / "results" / "checkpoints" / "phi_star.pt"
    predictor = load_frozen_predictor(ckpt_path, cfg)

    dt = float(cfg.sim["dt"])
    ccfg = cfg.conf
    remainders = InterpolationRemainders.from_params(
        dt=dt,
        a_err_max=float(ccfg["a_err_max"]),
        j_err_max=float(ccfg["j_err_max"]),
    )

    n_cal = int(ccfg["n_cal"])
    n_test = int(ccfg["n_test_cov"])
    n_splits = int(ccfg["n_splits"])
    variants = ["A", "B", "C", "D"]
    targets = [0.90, 0.95]

    print(f"[Stage 2] Running Split-Conformal calibration (N_cal={n_cal}, N_test={n_test}, splits={n_splits})...")
    t0 = time.perf_counter()

    # Collect per-split results for Table 4
    split_records: Dict[str, List[Dict[str, float]]] = {}
    alpha_quantiles_d: Dict[str, List[float]] = {f"{a:.2f}": [] for a in ccfg["alpha_sweep"]}

    for sp in range(n_splits):
        base_seed_cal = 500000 + sp * 50000
        base_seed_test = 800000 + sp * 50000

        # Strictly independent D_cal (exchangeable nominal/occlusion/vertiport scenes)
        cal_scenes = generate_scene_dataset(cfg, n_scenes=n_cal, base_seed=base_seed_cal, scenarios=(1, 2, 4))
        # Strictly independent held-out D_test across regimes
        test_all = generate_scene_dataset(cfg, n_scenes=n_test, base_seed=base_seed_test, scenarios=(1, 2, 4))
        test_s1 = [s for s in test_all if s.scenario_id == 1]
        test_s2 = [s for s in test_all if s.scenario_id == 2]
        test_s3_ood = generate_scene_dataset(
            cfg, n_scenes=max(20, n_test // 3), base_seed=base_seed_test + 25000,
            scenarios=(3,), gust_peak_override=float(cfg.wind["ood_gust_max"]),
        )

        # Cache predictions once per split for speed & exact fairness across variants
        cached_cal = [
            predictor.predict(s.ego_state, s.ego_goal, s.agent_hist, s.agent_mask, s.agent_dxy_dz, seed=base_seed_cal + i)
            for i, s in enumerate(cal_scenes)
        ]
        cached_test_all = [
            predictor.predict(s.ego_state, s.ego_goal, s.agent_hist, s.agent_mask, s.agent_dxy_dz, seed=base_seed_test + i)
            for i, s in enumerate(test_all)
        ]
        cached_s1 = [p for s, p in zip(test_all, cached_test_all) if s.scenario_id == 1]
        cached_s2 = [p for s, p in zip(test_all, cached_test_all) if s.scenario_id == 2]
        cached_s3 = [
            predictor.predict(s.ego_state, s.ego_goal, s.agent_hist, s.agent_mask, s.agent_dxy_dz, seed=base_seed_test + 25000 + i)
            for i, s in enumerate(test_s3_ood)
        ]

        from src.conformal.split_conformal import compute_scene_nonconformity_score, exact_order_statistic

        for var in variants:
            scores = [
                compute_scene_nonconformity_score(s, p, remainders, variant=var, eval_horizon=1)
                for s, p in zip(cal_scenes, cached_cal)
            ]
            if var == "D":
                for a in ccfg["alpha_sweep"]:
                    alpha_quantiles_d[f"{a:.2f}"].append(exact_order_statistic(scores, float(a)))

            for tgt in targets:
                alpha_cal = round(1.0 - tgt, 4)
                q_val = exact_order_statistic(scores, alpha_cal)
                cov_all = audit_continuous_full_state_coverage(predictor, test_all, q_val, cached_preds=cached_test_all)
                cov_s1 = audit_continuous_full_state_coverage(predictor, test_s1, q_val, cached_preds=cached_s1)
                cov_s2 = audit_continuous_full_state_coverage(predictor, test_s2, q_val, cached_preds=cached_s2)
                cov_s3 = audit_continuous_full_state_coverage(predictor, test_s3_ood, q_val, cached_preds=cached_s3)

                key = f"{var}_{tgt:.2f}"
                split_records.setdefault(key, []).append(
                    {
                        "q_val": q_val,
                        "cov_overall": cov_all["cov_full_pct"],
                        "cov_s1": cov_s1["cov_full_pct"],
                        "cov_s2": cov_s2["cov_full_pct"],
                        "cov_s3_ood": cov_s3["cov_full_pct"],
                        "mean_r0_p": cov_all["mean_r0_p"],
                    }
                )

    # Aggregate Mean +- Std across splits
    rows = []
    for tgt in targets:
        for var in variants:
            recs = split_records[f"{var}_{tgt:.2f}"]
            row = {"variant": var, "target": tgt}
            for col in ("q_val", "cov_overall", "cov_s1", "cov_s2", "cov_s3_ood", "mean_r0_p"):
                vals = [r[col] for r in recs]
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=0))
            rows.append(row)

    quantiles_summary = {
        a_str: float(np.mean(vals)) for a_str, vals in alpha_quantiles_d.items()
    }
    save_json_checked(
        {
            "smoke": smoke,
            "n_cal": n_cal,
            "n_splits": n_splits,
            "remainders": {
                "delta_p": remainders.delta_p,
                "delta_v": remainders.delta_v,
                "delta_a": remainders.delta_a,
            },
            "quantiles_variant_D": quantiles_summary,
        },
        ROOT / "results" / "checkpoints" / "conformal_quantiles.json",
    )

    out_table = ROOT / "results" / "tables"
    out_table.mkdir(parents=True, exist_ok=True)
    save_json_checked({"smoke": smoke, "rows": rows}, out_table / "table4_conformal_ablation.json")
    pd.DataFrame(rows).to_csv(out_table / "table4_conformal_ablation.csv", index=False)
    print(f"[Stage 2] Completed in {time.perf_counter() - t0:.1f}s. Saved Table 4 & conformal_quantiles.json.")


if __name__ == "__main__":
    main()
