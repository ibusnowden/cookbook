#!/usr/bin/env bash
#SBATCH --job-name=guard-v2-small
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-guard-v2-small-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} prompt_guard/train.py \
  --base-model jhu-clsp/mmBERT-small \
  --data-dir data/processed/prompt_guard_v2 \
  --output-dir runs/mmbert-prompt-guard-small-v2 \
  --max-length 1024 --epochs 3 --batch-size 32 --grad-accum 2 --lr 5e-5 --seed 102
