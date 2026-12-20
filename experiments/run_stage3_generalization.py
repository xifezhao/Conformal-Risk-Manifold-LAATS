"""Stage 3f: Zero-shot generalization experiments (no predictor retraining or recalibration).

Evaluates frozen phi* and calibrated q_{0.95} across 5 independent random seeds:
  (A) Mixed-equipage non-cooperative ratio sweep: p_nc in {0%, 25%, 50%, 75%, 100%}
  (B) Cross-urban building morphology generalization:
      - Sparse Suburban (low-rise setback, wide corridor)
      - Baseline Urban Canyon (standard Scenario 2 geometry)
      - Dense CBD High-Rise (4 tall prisms, narrow canyon, 2 emerging intruders)

Produces:
  - results/tables/table_generalization.json & .csv
  - results/figures/fig_generalization.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ExperimentConfig, load_config
from src.control.controllers import ControllerFlags
from src.dynamics.wind_field import ShearJet
from src.eval.export_latex import save_json_checked
from src.eval.metrics import aggregate_seed_metrics, load_frozen_predictor, run_episode
from src.sim.geometry import BuildingPrism
from src.sim.scenarios import NeighborAgent, ScenarioInstance, build_scenario

METRIC_KEYS = [
    "collision_pct",
    "downwash_viol_pct",
    "aero_viol_pct",
    "throughput_ac_h",
    "delay_s",
    "ver_pct",
    "deg_pct",
    "mrm_pct",
]


def build_mixed_equipage_scenario(
    cfg: ExperimentConfig,
    seed: int,
    p_nc: float,
    n_agents: int = 20,
) -> ScenarioInstance:
    """Scenario 1 dense merge with controlled non-cooperative ratio p_nc in [0, 1]."""
    sc = build_scenario(scenario_id=1, cfg=cfg, seed=seed, n_agents=n_agents)
    rng = np.random.default_rng(seed + 4242)
    n_nb = len(sc.neighbors)
    n_nc = int(round(p_nc * n_nb))
    nc_indices = set(rng.choice(n_nb, size=n_nc, replace=False).tolist()) if n_nc > 0 else set()
    for idx, ag in enumerate(sc.neighbors):
        if idx in nc_indices:
            ag.is_intruder = True
            ag.maneuver_amp = float(rng.uniform(0.95, 1.55))
        else:
            ag.is_intruder = False
            ag.maneuver_amp = float(rng.uniform(0.08, 0.22))
    return sc


def build_urban_morphology_scenario(
    cfg: ExperimentConfig,
    seed: int,
    morphology: str,
    n_agents: int = 20,
) -> ScenarioInstance:
    """Zero-shot urban building density generalization based on Scenario 2."""
    sc = build_scenario(scenario_id=2, cfg=cfg, seed=seed, n_agents=n_agents, occlusion_window=1.0)
    rng = np.random.default_rng(seed + 6161)

    if morphology == "sparse_suburban":
        sc.buildings = [
            BuildingPrism(36.0, 56.0, 13.0, 26.0, 0.0, 36.0),
        ]
        sc.corridor_half_width = 16.0
        if sc.neighbors:
            sc.neighbors[0].pos = np.array([62.0, 16.0, 30.0], dtype=np.float64)
            sc.neighbors[0].cruise_speed = 9.0
    elif morphology == "baseline_canyon":
        pass
    elif morphology == "dense_cbd":
        sc.buildings = [
            BuildingPrism(26.0, 48.0, 7.5, 22.0, 0.0, 64.0),
            BuildingPrism(14.0, 38.0, -23.0, -8.5, 0.0, 58.0),
            BuildingPrism(60.0, 82.0, 8.0, 24.0, 0.0, 68.0),
            BuildingPrism(54.0, 76.0, -24.0, -9.0, 0.0, 60.0),
        ]
        sc.corridor_half_width = 8.5
        intr2_pos = np.array([86.0 + float(rng.uniform(-1.5, 1.5)), 15.0, 30.0 + float(rng.uniform(-1.0, 1.0))], dtype=np.float64)
        intr2_goal = np.array([83.0, -18.0, 30.0], dtype=np.float64)
        d2 = intr2_goal - intr2_pos
        v2 = d2 / max(float(np.linalg.norm(d2)), 1e-6) * 11.5
        sc.neighbors.append(
            NeighborAgent(
                agent_id=len(sc.neighbors) + 1,
                kind="uav",
                pos=intr2_pos,
                vel=v2,
                acc=np.zeros(3, dtype=np.float64),
                goal=intr2_goal,
                cruise_speed=11.5,
                d_xy=sc.ego_params.d_xy,
                d_z=sc.ego_params.d_z,
                r_body=float(cfg.safety["r_intr"]),
                is_intruder=True,
                maneuver_mode=4,
                maneuver_amp=0.45,
                phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            )
        )
        sc.wind.jets.append(ShearJet(center=np.array([82.0, 8.5, 30.0]), velocity=np.array([1.4, -2.2, -0.3]), sigma=15.0))
    else:
        raise ValueError(f"Unknown morphology: {morphology}")

    return sc


def _run_level_worker(job: Tuple[str, Any, bool, float, int, int]) -> List[Dict[str, Any]]:
    """Run one (experiment, level) across all 3 methods & all seeds in an isolated worker."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    exp_kind, level_val, smoke, q_005, n_seeds, eps_per_seed = job
    cfg = load_config(smoke=smoke, base_dir=ROOT)
    predictor = load_frozen_predictor(ROOT / "results" / "checkpoints" / "phi_star.pt", cfg)

    methods = [
        ("proposed_mode1", ControllerFlags(method="proposed_mode1", q_conformal=q_005)),
        ("nominal_hocbf", ControllerFlags(method="nominal_hocbf")),
        ("worst_case_reach", ControllerFlags(method="worst_case_reach")),
    ]

    rows: List[Dict[str, Any]] = []
    if exp_kind == "mixed_equipage":
        p_nc = float(level_val)
        gust_scale = 0.20 + 0.55 * p_nc
        for mname, flags in methods:
            recs = []
            for sg in range(n_seeds):
                for ep in range(eps_per_seed):
                    seed = 710000 + int(round(p_nc * 100)) * 100 + sg * 20 + ep
                    sc = build_mixed_equipage_scenario(cfg, seed=seed, p_nc=p_nc, n_agents=20)
                    rec = run_episode(
                        cfg, flags, predictor, scenario_id=1, seed=seed, n_agents=20,
                        scenario_override=sc, gust_scale_override=gust_scale,
                    )
                    rec["seed_group"] = sg
                    recs.append(rec)
            agg = aggregate_seed_metrics(recs, METRIC_KEYS)
            row: Dict[str, Any] = {"experiment": "mixed_equipage", "level": f"{int(round(p_nc * 100))}%", "p_nc": p_nc, "method": mname}
            for k in METRIC_KEYS:
                row[f"{k}_mean"] = agg[k]["mean"]
                row[f"{k}_std"] = agg[k]["std"]
            rows.append(row)
    else:
        morph = str(level_val)
        morph_idx = ["sparse_suburban", "baseline_canyon", "dense_cbd"].index(morph)
        for mname, flags in methods:
            recs = []
            for sg in range(n_seeds):
                for ep in range(eps_per_seed):
                    seed = 750000 + morph_idx * 1000 + sg * 20 + ep
                    sc = build_urban_morphology_scenario(cfg, seed=seed, morphology=morph, n_agents=20)
                    rec = run_episode(
                        cfg, flags, predictor, scenario_id=2, seed=seed, n_agents=20,
                        scenario_override=sc,
                    )
                    rec["seed_group"] = sg
                    recs.append(rec)
            agg = aggregate_seed_metrics(recs, METRIC_KEYS)
            row = {"experiment": "urban_morphology", "level": morph, "p_nc": -1.0, "method": mname}
            for k in METRIC_KEYS:
                row[f"{k}_mean"] = agg[k]["mean"]
                row[f"{k}_std"] = agg[k]["std"]
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--eps-per-seed", type=int, default=0)
    args = parser.parse_args()

    smoke = args.smoke or (not args.full)
    cfg = load_config(smoke=smoke, base_dir=ROOT)
    with open(ROOT / "results" / "checkpoints" / "conformal_quantiles.json", "r", encoding="utf-8") as f:
        q_005 = float(json.load(f)["quantiles_variant_D"].get("0.05", 2.505))

    n_seeds = int(cfg.conf["n_seeds"])
    eps_per_seed = args.eps_per_seed if args.eps_per_seed > 0 else (2 if smoke else 6)

    p_nc_list = [0.0, 0.5, 1.0] if smoke else [0.0, 0.25, 0.50, 0.75, 1.0]
    morph_list = ["sparse_suburban", "baseline_canyon", "dense_cbd"]

    jobs: List[Tuple[str, Any, bool, float, int, int]] = []
    for p_nc in p_nc_list:
        jobs.append(("mixed_equipage", p_nc, smoke, q_005, n_seeds, eps_per_seed))
    for morph in morph_list:
        jobs.append(("urban_morphology", morph, smoke, q_005, n_seeds, eps_per_seed))

    t0 = time.perf_counter()
    print(f"[Stage 3f] Parallel generalization (smoke={smoke}, seeds={n_seeds}, eps/seed={eps_per_seed}, workers={args.workers})...", flush=True)

    mixed_rows: List[Dict[str, Any]] = []
    morph_rows: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        fut_to_job = {ex.submit(_run_level_worker, j): j for j in jobs}
        for fut in as_completed(fut_to_job):
            j = fut_to_job[fut]
            res_rows = fut.result()
            if j[0] == "mixed_equipage":
                mixed_rows.extend(res_rows)
            else:
                morph_rows.extend(res_rows)
            print(f"  [Done {j[0]}={j[1]}] ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Sort deterministically
    m_order = {"proposed_mode1": 0, "nominal_hocbf": 1, "worst_case_reach": 2}
    morph_order = {"sparse_suburban": 0, "baseline_canyon": 1, "dense_cbd": 2}
    mixed_rows.sort(key=lambda r: (r["p_nc"], m_order[r["method"]]))
    morph_rows.sort(key=lambda r: (morph_order[r["level"]], m_order[r["method"]]))

    all_rows = mixed_rows + morph_rows
    out_tables = ROOT / "results" / "tables"
    out_figs = ROOT / "results" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    payload = {
        "smoke": smoke,
        "q_conformal": q_005,
        "n_seeds": n_seeds,
        "episodes_per_seed": eps_per_seed,
        "mixed_equipage": mixed_rows,
        "urban_morphology": morph_rows,
    }
    save_json_checked(payload, out_tables / "table_generalization.json")
    save_json_checked(payload, out_figs / "fig_generalization.json")
    pd.DataFrame(all_rows).to_csv(out_tables / "table_generalization.csv", index=False)
    print(f"[Stage 3f] Complete in {time.perf_counter() - t0:.1f}s. Saved table_generalization & fig_generalization.", flush=True)


if __name__ == "__main__":
    main()
