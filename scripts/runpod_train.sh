#!/usr/bin/env bash
# Turnkey QLoRA training for o11y-alert-tuner-4b on a RunPod GPU pod (or any CUDA box).
#
# Prereqs before running:
#   1. `make generate` then `make distill` -> data/train_verified.jsonl exists.
#   2. Copy this repository (including data/train_verified.jsonl) onto the pod.
#   3. Run this script from inside the repo.
#
# It creates a local venv with --system-site-packages so it reuses a
# preinstalled CUDA torch instead of re-downloading it (RunPod images ship
# torch system-wide and PIP is PEP 668 locked). Override with TRAIN_VENV.
set -euo pipefail

cd "$(dirname "$0")/.."

VENV="${TRAIN_VENV:-$PWD/.venv-train}"
export HF_HOME="${HF_HOME:-$PWD/.hf-cache}"
export PIP_DISABLE_PIP_VERSION_CHECK=1

if [ ! -x "$VENV/bin/python" ]; then
    echo "==> Creating venv at $VENV (inherits preinstalled torch)"
    python3 -m venv --system-site-packages "$VENV"
fi

echo "==> Installing training dependencies"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r training/requirements-train.txt

echo "==> GPU"
nvidia-smi || echo "WARNING: no GPU detected"

DATASET="${DATASET:-data/train_verified.jsonl}"
EPOCHS="${EPOCHS:-3}"
if [ ! -f "$DATASET" ]; then
    echo "ERROR: $DATASET not found. Run 'make distill' locally first or set DATASET=." >&2
    exit 1
fi

echo "==> Training"
"$VENV/bin/python" training/train_qlora.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --dataset "$DATASET" --epochs "$EPOCHS" ${TRAIN_ARGS:-}

echo
echo "==> Done. Outputs:"
echo "    adapter: training/output/adapter"
echo "    merged : training/output/merged"
echo
echo "Pull them back with rsync/scp or RunPod cloud sync, then quantize with llama.cpp."
