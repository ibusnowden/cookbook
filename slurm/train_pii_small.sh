#!/usr/bin/env bash
#SBATCH --job-name=pii-mmbert-small
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-pii-small-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
mkdir -p logs
${PYTHON_BIN:-python3} pii_redaction/train.py \
  --base-model jhu-clsp/mmBERT-small \
  --data-dir data/processed/pii_unified \
  --output-dir runs/mmbert-pii-redaction-small \
  --max-length 1024 \
  --epochs 3 \
  --batch-size 32 \
  --grad-accum 2 \
  --lr 8e-5 \
  --eval-steps 1500 \
  --seed 42
