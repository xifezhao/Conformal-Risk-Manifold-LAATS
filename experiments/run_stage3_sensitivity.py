"""Stage 3c: 3x3 Parametric Sensitivity Analysis (Traffic Density N, Wind Gust, Occlusion W*).

Produces:
  - results/figures/fig4_sensitivity.json  (aligned with fig:sensitivity)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.control.controllers import ControllerFlags
from src.eval.export_latex import save_json_checked
from src.eval.metrics import load_frozen_predictor, run_episode


def _run_sweep(
    cfg,
    predictor,
    q_005: float,
    sweep_name: str,
    values: List[Any],
    scenario_id: int,
    raw_dir: Path,
) -> Dict[str, List[Dict[str, float]]]:
    n_seeds = int(cfg.conf["n_seeds"])
    n_ep = max(2, int(cfg.exp["episodes_per_scenario"]) // 4)
    out: Dict[str, List[Dict[str, float]]] = {"mode1": [], "mode2": []}

    for val in values:
        for m_key, flags in [
            ("mode1", ControllerFlags(method="proposed_mode1", q_conformal=q_005)),
            ("mode2", ControllerFlags(method="cvar_mode2", eps_cvar=0.05)),
        ]:
            ckpt = raw_dir / f"{sweep_name}_{m_key}_{val}.json"
            if ckpt.exists():
                with open(ckpt, "r", encoding="utf-8") as f:
                    pt = json.load(f)
            else:
                tp_s, eint_s, deg_s, mrm_s = [], [], [], []
                for s_idx in range(n_seeds):
                    tp_e, eint_e, deg_e, mrm_e = [], [], [], []
                    for ep in range(n_ep):
                        seed = 600000 + scenario_id * 10000 + s_idx * 100 + ep
                        kw: Dict[str, Any] = {"n_agents": 20, "gust_peak_override": None, "occlusion_window": 1.0}
                        if sweep_name == "density":
                            kw["n_agents"] = int(val)
                        elif sweep_name == "gust":
                            kw["gust_peak_override"] = float(val)
                        elif sweep_name == "occlusion_w":
                            kw["occlusion_window"] = float(val)
                        rec = run_episode(cfg, flags, predictor, scenario_id, seed, **kw)
                        tp_e.append(rec["throughput_ac_h"])
                        eint_e.append(rec["e_int"])
                        deg_e.append(rec["deg_pct"])
                        mrm_e.append(rec["mrm_pct"])
                    tp_s.append(float(np.mean(tp_e)))
                    eint_s.append(float(np.mean(eint_e)))
                    deg_s.append(float(np.mean(deg_e)))
                    mrm_s.append(float(np.mean(mrm_e)))
                pt = {
                    "x": float(val),
                    "throughput_mean": float(np.mean(tp_s)),
                    "throughput_std": float(np.std(tp_s)),
                    "e_int_mean": float(np.mean(eint_s)),
                    "e_int_std": float(np.std(eint_s)),
                    "deg_pct_mean": float(np.mean(deg_s)),
                    "deg_pct_std": float(np.std(deg_s)),
                    "mrm_pct_mean": float(np.mean(mrm_s)),
                    "mrm_pct_std": float(np.std(mrm_s)),
                }
                save_json_checked(pt, ckpt)
            out[m_key].append(pt)
    return out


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

    raw_dir = ROOT / "results" / "raw" / "sensitivity"
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("[Stage 3c] Running 3x3 parametric sensitivity sweeps (density, wind gust, occlusion W*)...")

    result = {
        "smoke": smoke,
        "density": _run_sweep(cfg, predictor, q_005, "density", cfg.exp["densities"], 1, raw_dir),
        "gust": _run_sweep(cfg, predictor, q_005, "gust", cfg.exp["gust_sweep"], 3, raw_dir),
        "occlusion_w": _run_sweep(cfg, predictor, q_005, "occlusion_w", cfg.exp["occlusion_windows"], 2, raw_dir),
    }

    out_fig = ROOT / "results" / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    save_json_checked(result, out_fig / "fig4_sensitivity.json")
    print(f"[Stage 3c] Done in {time.perf_counter() - t0:.1f}s. Saved Fig. 4 data.")


if __name__ == "__main__":
    main()
