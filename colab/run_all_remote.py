"""Unified runner for full or smoke pipeline (local or Google Colab remote execution).

Usage:
  python colab/run_all_remote.py --smoke
  python colab/run_all_remote.py --full
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(module: str, mode_flag: str) -> None:
    cmd = [sys.executable, "-m", module, mode_flag]
    print(f"\n==================== Running: {' '.join(cmd)} ====================", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"==================== Finished {module} in {time.perf_counter() - t0:.1f}s ====================", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--pack", action="store_true", help="Pack results/ into results.tar.gz for colab download")
    args = parser.parse_args()

    mode_flag = "--full" if args.full else "--smoke"
    t_all = time.perf_counter()

    steps = [
        "experiments.run_stage1_train",
        "experiments.run_stage2_conformal",
        "experiments.run_stage3_benchmark",
        "experiments.run_stage3_pareto",
        "experiments.run_stage3_sensitivity",
        "experiments.run_stage3_ablation",
        "experiments.run_stage3_runtime",
    ]
    for mod in steps:
        run_step(mod, mode_flag)

    if args.pack:
        out_tar = ROOT / "results.tar.gz"
        with tarfile.open(out_tar, "w:gz") as tar:
            tar.add(ROOT / "results", arcname="results")
        print(f"\nPacked results archive -> {out_tar} ({out_tar.stat().st_size / 1024:.1f} KB)")

    print(f"\nAll stages completed ({mode_flag}) in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
