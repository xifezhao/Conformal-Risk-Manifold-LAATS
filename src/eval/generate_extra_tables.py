"""Generate paired statistical significance and Pareto audit tables from saved results.

Reads existing real experiment outputs in code/results/ (no simulation rerun) and writes:
  - code/results/tables/table_stat_significance.json & .csv
  - code/results/tables/table_pareto_audit.csv
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta function I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_ttest(x: List[float], y: List[float]) -> Tuple[float, float, float, float]:
    """Return (mean_diff, std_diff, t_stat, p_two_tailed) for paired samples (x - y)."""
    assert len(x) == len(y) and len(x) >= 2
    n = len(x)
    diffs = [a - b for a, b in zip(x, y)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    std_d = math.sqrt(var_d)
    try:
        from scipy.stats import ttest_rel  # type: ignore

        res = ttest_rel(x, y)
        t_stat = float(res.statistic)
        p_val = float(res.pvalue)
        if math.isnan(p_val):
            t_stat, p_val = 0.0, 1.0
    except Exception:
        if std_d < 1e-15:
            t_stat, p_val = 0.0, 1.0
        else:
            t_stat = mean_d / (std_d / math.sqrt(n))
            df = n - 1
            p_val = _betainc(df / 2.0, 0.5, df / (df + t_stat * t_stat))
    return mean_d, std_d, t_stat, p_val


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    bdir = root / "results" / "raw" / "benchmark"
    out_dir = root / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all episode records keyed by (method, scenario_id, seed_group, seed)
    ep_map: Dict[Tuple[str, int, str, int], dict] = {}
    seed_map: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

    for f in sorted(bdir.glob("*.json")):
        if f.name.startswith("._"):
            continue
        eps = json.loads(f.read_text(encoding="utf-8"))
        sg = f.stem.split("_seed")[-1]
        for ep in eps:
            m = str(ep["method"])
            sc = int(ep["scenario_id"])
            sd = int(ep["seed"])
            ep_map[(m, sc, sg, sd)] = ep
            seed_map[(m, sg)].append(ep)

    metrics = [
        ("collision_pct", "Collision Rate (%)"),
        ("downwash_viol_pct", "Downwash Viol. (%)"),
        ("aero_viol_pct", "Aero. Viol. (%)"),
        ("throughput_ac_h", "Throughput (ac/h)"),
        ("delay_s", "Mean Delay (s)"),
    ]
    baselines = [
        ("unfiltered", "(i) Unfiltered Planner"),
        ("nominal_hocbf", "(ii) Nominal HOCBF-QP"),
        ("worst_case_reach", "(iii) Worst-Case Reach."),
        ("cvar_mode2", "(iv) CVaR Mode 2"),
    ]

    # Collect common episode keys and seed groups
    mode1_ep_keys = sorted([(sc, sg, sd) for (m, sc, sg, sd) in ep_map if m == "proposed_mode1"])
    seed_groups = sorted({sg for (m, sg) in seed_map if m == "proposed_mode1"})

    stat_out: Dict[str, object] = {
        "n_episodes_paired": len(mode1_ep_keys),
        "n_seeds_paired": len(seed_groups),
        "test": "two-tailed paired t-test (Mode 1 - Baseline)",
        "comparisons": [],
    }
    csv_rows: List[Dict[str, object]] = []

    for b_key, b_label in baselines:
        comp_entry: Dict[str, object] = {"baseline": b_key, "label": b_label, "metrics": {}}
        for m_key, m_label in metrics:
            # Episode-level paired (n=200)
            x_ep = [float(ep_map[("proposed_mode1", sc, sg, sd)][m_key]) for (sc, sg, sd) in mode1_ep_keys]
            y_ep = [float(ep_map[(b_key, sc, sg, sd)][m_key]) for (sc, sg, sd) in mode1_ep_keys]
            d_ep, sd_ep, t_ep, p_ep = paired_ttest(x_ep, y_ep)

            # Seed-level paired (n=5)
            x_sd = [
                sum(float(e[m_key]) for e in seed_map[("proposed_mode1", sg)]) / len(seed_map[("proposed_mode1", sg)])
                for sg in seed_groups
            ]
            y_sd = [
                sum(float(e[m_key]) for e in seed_map[(b_key, sg)]) / len(seed_map[(b_key, sg)])
                for sg in seed_groups
            ]
            d_sd, sd_sd, t_sd, p_sd = paired_ttest(x_sd, y_sd)

            base_mean = sum(y_ep) / len(y_ep)
            rel_pct = (100.0 * d_ep / base_mean) if abs(base_mean) > 1e-9 else float("nan")

            comp_entry["metrics"][m_key] = {
                "delta_mean": d_ep,
                "delta_std_ep": sd_ep,
                "delta_std_seed": sd_sd,
                "rel_change_pct": None if math.isnan(rel_pct) else rel_pct,
                "t_ep": t_ep,
                "p_ep": p_ep,
                "stars_ep": sig_stars(p_ep),
                "t_seed": t_sd,
                "p_seed": p_sd,
                "stars_seed": sig_stars(p_sd),
            }
            csv_rows.append(
                {
                    "baseline": b_key,
                    "metric": m_key,
                    "delta_mean": round(d_ep, 4),
                    "delta_std_ep": round(sd_ep, 4),
                    "delta_std_seed": round(sd_sd, 4),
                    "rel_change_pct": "" if math.isnan(rel_pct) else round(rel_pct, 2),
                    "p_ep_n200": f"{p_ep:.4e}",
                    "stars_ep": sig_stars(p_ep),
                    "p_seed_n5": f"{p_sd:.4e}",
                    "stars_seed": sig_stars(p_sd),
                }
            )
        stat_out["comparisons"].append(comp_entry)

    (out_dir / "table_stat_significance.json").write_text(json.dumps(stat_out, indent=2), encoding="utf-8")
    with open(out_dir / "table_stat_significance.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # 2) Build table_pareto_audit.csv from fig2_pareto.json, conformal_quantiles.json, and table4
    fig2 = json.loads((root / "results" / "figures" / "fig2_pareto.json").read_text(encoding="utf-8"))
    t4 = json.loads((root / "results" / "tables" / "table4_conformal_ablation.json").read_text(encoding="utf-8"))
    # Exact mean dispersion scale bar_sigma_0^p from Variant D at 0.95
    var_d_95 = [r for r in t4["rows"] if r["variant"] == "D" and abs(r["target"] - 0.95) < 1e-6][0]
    sigma_p_bar = var_d_95["mean_r0_p_mean"] / var_d_95["q_val_mean"]

    audit_rows = []
    for row in fig2["mode1"]:
        alpha = float(row["alpha"])
        q_val = float(row["q_val"])
        r0_p = q_val * sigma_p_bar
        fv_mean = float(row["false_ver_mean"])
        fv_std = float(row["false_ver_std"])
        budget = float(row["thm5_budget"])
        status = "Certified" if fv_mean <= budget else "Tight-alpha shift"
        audit_rows.append(
            {
                "alpha_cal": alpha,
                "q_val": round(q_val, 3),
                "mean_r0_p_m": round(r0_p, 3),
                "downwash_viol_mean": round(float(row["risk_pct_mean"]), 2),
                "downwash_viol_std": round(float(row["risk_pct_std"]), 2),
                "throughput_mean": round(float(row["throughput_mean"]), 1),
                "throughput_std": round(float(row["throughput_std"]), 1),
                "false_ver_mean": round(fv_mean, 4),
                "false_ver_std": round(fv_std, 4),
                "thm5_budget": round(budget, 4),
                "audit_status": status,
            }
        )

    with open(out_dir / "table_pareto_audit.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_rows)

    print(f"Wrote {out_dir / 'table_stat_significance.json'} & .csv (n_ep={len(mode1_ep_keys)}, n_seeds={len(seed_groups)})")
    print(f"Wrote {out_dir / 'table_pareto_audit.csv'} (sigma_p_bar={sigma_p_bar:.6f} m)")
    print("\n=== PAIRED SIGNIFICANCE SUMMARY (Mode 1 - Baseline) ===")
    for c in stat_out["comparisons"]:
        print(f"\nvs. {c['label']}:")
        for m_key, _ in metrics:
            mm = c["metrics"][m_key]
            print(
                f"  {m_key:18s}: delta={mm['delta_mean']:+8.2f} | "
                f"ep(n=200) p={mm['p_ep']:.3e} ({mm['stars_ep']:3s}) | "
                f"seed(n=5) p={mm['p_seed']:.3e} ({mm['stars_seed']:3s})"
            )
    print("\n=== PARETO AUDIT TABLE ===")
    for r in audit_rows:
        print(r)


if __name__ == "__main__":
    main()
