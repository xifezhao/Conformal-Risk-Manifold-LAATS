# Conformal-Calibrated Risk Manifolds and Hierarchical Safety Filtering for Safe Operations of Low-Altitude Aerial Transportation Systems

Official research code and benchmark artifacts accompanying the manuscript submitted to *Transportation Research Part C: Emerging Technologies*:

> **Conformal-Calibrated Risk Manifolds and Hierarchical Safety Filtering for Safe Operations of Low-Altitude Aerial Transportation Systems**  
> Haiying Dong (ORCID: [0000-0002-3909-3246](https://orcid.org/0000-0002-3909-3246)) and Xiaofei Zhao\* (ORCID: [0000-0003-0772-8240](https://orcid.org/0000-0003-0772-8240))  
> \*Corresponding author: `xifizhao@gmail.com`

---

## Overview

This repository provides a reproducible 3D urban low-altitude aerial transportation systems (LAATS) simulation testbed and the complete three-stage pipeline:

1. **Stage 1 — Offline Predictor Training (`experiments/run_stage1_train.py`)**  
   Trains and freezes a lightweight, permutation-equivariant topology-conditioned flow-matching multi-agent trajectory predictor ($\phi^*$).
2. **Stage 2 — Post-Training Independent Split-Conformal Calibration (`experiments/run_stage2_conformal.py`)**  
   Performs scene-level Split-Conformal calibration on a strictly disjoint calibration set ($\mathcal{D}_{\mathrm{cal}}, N_{\mathrm{cal}}=500$) using exact order statistics and deploy-time deterministic interpolation remainders across position, velocity, and acceleration channels ($\mathbf{p}, \mathbf{v}, \mathbf{a}$).
3. **Stage 3 — Online 20 Hz Three-Tier Safety Filtering & Benchmarking (`experiments/run_stage3_*.py`)**  
   Evaluates the drag- and gravity-compensated, Pontryagin-tightened 3D thrust–tilt polytope ($\mathcal{U}_{\mathrm{poly}}^{\mathrm{rob}}$), fixed-center 3D building-occlusion reachable spheres, zero-slack Level-1 QP (with KKT/Farkas diagnostics), hard-physics lexicographic Level-2 degraded QP, multi-step cumulative reachable-set minimal risk maneuvers (MRM), and explicit runtime certification states (`SAFETY_VERIFIED`, `SAFETY_DEGRADED`, `SAFETY_UNVERIFIED`).

---

## Repository Structure

```text
.
├── configs/
│   ├── default.yaml               # Full paper configuration (aligned with Appendix C)
│   └── smoke.yaml                 # Lightweight configuration for rapid local testing
├── src/
│   ├── config.py                  # YAML config loader
│   ├── dynamics/
│   │   ├── vehicle.py             # 3D translational-attitude dynamics, drag, actuator limits
│   │   ├── wind_field.py          # Spatially varying urban wind shear & OOD gust model
│   │   └── polytope.py            # 26-face thrust sphere + 12-gon tilt cone + Pontryagin tightening
│   ├── sim/
│   │   ├── geometry.py            # 3D building prisms & ray-cast occlusion blind volumes
│   │   ├── scenarios.py           # Scenarios 1–4 (Merge, Occlusion, Wind OOD, Vertiport)
│   │   └── dataset.py             # Independent scene-level D_train / D_cal / D_test splits
│   ├── predictor/
│   │   ├── flow_matching.py       # Topology-conditioned flow-matching predictor (phi)
│   │   └── inference.py           # Heun ODE rollout, mode resampling, Top-m screening
│   ├── conformal/
│   │   └── split_conformal.py     # Exact order statistic & continuous-time tube (Variants A–D)
│   ├── control/
│   │   ├── barriers.py            # Downwash HOCBF, closed-form Delta_conf, Mode 2 CVaR, occlusion barriers
│   │   ├── qp_solver.py           # Ruiz-equilibrated OSQP Level-1 & Level-2 lexicographic QPs
│   │   ├── allocation_cert.py     # Actuator projection, zero-violation check, RK4 verification
│   │   ├── mrm.py                 # Multi-step cumulative reachable-set contingency MRM
│   │   └── controllers.py         # Unified controller interfaces (5 baselines / modes)
│   └── eval/
│       ├── metrics.py             # Safety, throughput, delay, jerk, pre-clipping aero violation
│       ├── export_latex.py        # Summary CSV/JSON export helpers
│       └── generate_extra_tables.py # Paired t-test significance & Theorem 3 audit tables
├── experiments/
│   ├── run_stage1_train.py        # Stage 1 predictor training & checkpoint freezing
│   ├── run_stage2_conformal.py    # Stage 2 Split-Conformal calibration (Table C.13 / Fig. 2)
│   ├── run_stage3_benchmark.py    # Main 5-seed benchmark (Table 5 / Figs. 3–4)
│   ├── run_stage3_pareto.py       # alpha_cal / epsilon Pareto sweep (Fig. 3 / Table C.12)
│   ├── run_stage3_sensitivity.py  # 3x3 sensitivity sweeps (Fig. 6)
│   ├── run_stage3_ablation.py     # Leave-one-out ablations (Table C.14 / Fig. 8)
│   ├── run_stage3_generalization.py # Zero-shot mixed-equipage & cross-urban sweeps (Fig. 7 / Table C.15)
│   ├── eval_predictor_metrics.py  # Held-out predictor ADE/FDE/RMSE vs. CV baseline (Sec. 6.1)
│   └── run_stage3_runtime.py      # End-to-end & bimodal T_cert latency profiling (Table 7 / Fig. 9)
├── colab/
│   ├── colab_pipeline.sh          # End-to-end Google Colab CLI runner
│   └── run_all_remote.py          # Remote Stage 1–3 orchestration script
├── tests/
│   └── test_core.py               # Core unit tests (dynamics, polytope, conformal, QP, MRM)
├── results/
│   ├── checkpoints/               # Frozen phi_star.pt, conformal_quantiles.json, train log
│   ├── tables/                    # Reproducible CSV/JSON tables for Tables 4–7 & Appendix C
│   ├── figures/                   # Aggregated JSON/CSV plot data for Figs. 2–8
│   └── raw/                       # Per-seed raw evaluation outputs (benchmark/pareto/ablation/sensitivity)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/xifezhao/Conformal-Risk-Manifold-LAATS.git
cd Conformal-Risk-Manifold-LAATS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Or for exact pinned versions recorded from the reference environment:
# pip install -r requirements-lock.txt
```

---

## Reproducing Results

### 1. Unit Tests & Smoke Verification

```bash
pytest -q
python experiments/run_stage1_train.py --smoke
python experiments/run_stage2_conformal.py --smoke
python experiments/run_stage3_benchmark.py --smoke
```

### 2. Full Benchmark Pipeline

To run the full paper configuration (`configs/default.yaml`, 5 independent random seeds across Scenarios 1–4):

```bash
# Stage 1: Train & freeze predictor phi*
python experiments/run_stage1_train.py --full

# Stage 2: Post-training Split-Conformal calibration (N_cal = 500)
python experiments/run_stage2_conformal.py --full

# Stage 3: Benchmark, Pareto sweep, sensitivity, generalization, ablation, and latency profiling
python experiments/run_stage3_benchmark.py --full
python experiments/run_stage3_pareto.py --full
python experiments/run_stage3_sensitivity.py --full
python experiments/run_stage3_generalization.py --full
python experiments/run_stage3_ablation.py --full
python experiments/run_stage3_runtime.py --full
python experiments/run_stage3_runtime.py --full --out-prefix table7_bimodal_cert

# Upstream predictor accuracy audit & statistical significance / Theorem 3 tables
python experiments/eval_predictor_metrics.py --full
python src/eval/generate_extra_tables.py
```

### 3. Pre-computed Results Mapping

All archived outputs in `results/` correspond directly to the manuscript:

| Artifact | Manuscript Reference |
| :--- | :--- |
| `results/tables/table4_conformal_ablation.{csv,json}` | Table C.13 & Fig. 2 |
| `results/tables/table5_main_benchmark.{csv,json}` | Table 5 |
| `results/tables/table_stat_significance.{csv,json}` | Table 6 |
| `results/tables/table6_component_ablation.{csv,json}` | Table C.14 & Fig. 8 |
| `results/tables/table7_runtime_breakdown.{csv,json}` | Table 7 & Fig. 9 |
| `results/tables/table7_bimodal_cert.{csv,json}` | Table 7 Notes (bimodal $T_{\mathrm{cert}}$ breakdown) |
| `results/tables/table_generalization.{csv,json}` | Table C.15 & Fig. 7 |
| `results/tables/predictor_metrics.{csv,json}` | Section 6.1 (held-out $\phi^*$ ADE/FDE/RMSE) |
| `results/tables/table_pareto_audit.csv` | Table C.12 & Fig. 3b |
| `results/figures/fig2_pareto.{json,csv}` | Fig. 3 |
| `results/figures/fig_scenario_breakdown.json` | Fig. 4 & Table C.11 |
| `results/figures/fig3_case_studies.json` | Fig. 5 |
| `results/figures/fig4_sensitivity.json` | Fig. 6 |
| `results/figures/fig_generalization.json` | Fig. 7 |

---

## Data & Code Availability

- **Datasets:** All training ($\mathcal{D}_{\mathrm{train}}$), calibration ($\mathcal{D}_{\mathrm{cal}}$), and evaluation ($\mathcal{D}_{\mathrm{test}}$) scenes are procedurally generated by `src/sim/dataset.py` using fixed configurations in `configs/default.yaml`; no external or proprietary datasets are required.
- **Random Seeds:** All multi-seed benchmarks and ablations use independent seeds `0–4` (`n_seeds: 5`, `n_splits: 5`).
- **Pre-computed Artifacts:** The frozen Stage 1 predictor checkpoint (`results/checkpoints/phi_star.pt`), calibrated order-statistic quantiles (`results/checkpoints/conformal_quantiles.json`), summary tables (`results/tables/`), figure data (`results/figures/`), and raw per-seed JSON outputs (`results/raw/`) are archived directly in this repository.
- **Reference Compute Environment:** Full experiments and latency profiling were executed on a single NVIDIA L4 GPU (PyTorch predictor inference) paired with an x86\_64 CPU (OSQP solver); Stage 1 training completed in `74.7 s` (`results/checkpoints/stage1_train_log.json`).
- **Archival Release:** Tagged release `v1.1.0` corresponds to the camera-ready pre-submission manuscript version (including zero-shot generalization, predictor accuracy audit, and bimodal $T_{\mathrm{cert}}$ profiling). A permanent versioned Zenodo DOI will be minted and linked here upon manuscript acceptance.

## Intended Use & Limitations

This software is provided strictly for **simulation-based academic research and reproducibility validation**. No airworthiness, regulatory, or operational safety certification is implied. The controller must **not** be deployed on physical UAVs or eVTOL aircraft without independent verification, hardware-in-the-loop testing, high-fidelity wake/turbulence modeling, and formal safety assessment.

## Use of Generative AI

During the preparation of this work, the authors used **Gemini** and **ChatGPT** in order to improve readability and language clarity. All technical content, mathematical derivations, simulation code, experimental results, and conclusions were reviewed, edited, and verified by the authors, who take full responsibility for the repository and accompanying manuscript.

## Citation

If you find this code or benchmark useful, please cite:

```bibtex
@article{dong2026conformal_laats,
  title   = {Conformal-Calibrated Risk Manifolds and Hierarchical Safety Filtering for Safe Operations of Low-Altitude Aerial Transportation Systems},
  author  = {Dong, Haiying and Zhao, Xiaofei},
  journal = {Transportation Research Part C: Emerging Technologies},
  year    = {2026},
  note    = {Submitted for review}
}
```

## License

This project is released under the [MIT License](LICENSE).
