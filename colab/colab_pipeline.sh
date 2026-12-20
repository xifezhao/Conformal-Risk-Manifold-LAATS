#!/usr/bin/env bash
# Google Colab CLI orchestration script for Stage 3 full experiments.
# Requires: google-colab-cli installed & authenticated (`colab auth`).
set -euo pipefail

SESSION_NAME="${COLAB_SESSION:-laats-exp}"
GPU_TYPE="${COLAB_GPU:-T4}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "[1/5] Provisioning Colab session '$SESSION_NAME' (GPU=$GPU_TYPE)..."
colab new -s "$SESSION_NAME" --gpu "$GPU_TYPE"

echo "[2/5] Installing Python dependencies on remote runtime..."
colab install -s "$SESSION_NAME" -r "$CODE_DIR/requirements.txt"

echo "[3/5] Packaging and uploading code/ archive..."
tar -czf /tmp/laats_code.tar.gz --exclude='results' --exclude='__pycache__' --exclude='.venv' -C "$CODE_DIR" .
colab upload -s "$SESSION_NAME" /tmp/laats_code.tar.gz laats_code.tar.gz

echo "[4/5] Running full Stage 1 -> Stage 2 -> Stage 3 experiments remotely..."
colab exec -s "$SESSION_NAME" -c "
import os, subprocess, tarfile
os.makedirs('/content/laats_code', exist_ok=True)
with tarfile.open('/content/laats_code.tar.gz', 'r:gz') as tf:
    tf.extractall('/content/laats_code')
subprocess.run(['python3', 'colab/run_all_remote.py', '--full', '--pack'], cwd='/content/laats_code', check=True)
"

echo "[5/5] Downloading results.tar.gz back to local code/results/..."
colab download -s "$SESSION_NAME" /content/laats_code/results.tar.gz "$CODE_DIR/results.tar.gz"
tar -xzf "$CODE_DIR/results.tar.gz" -C "$CODE_DIR"
echo "Done! All full experiment artifacts extracted into $CODE_DIR/results/."
