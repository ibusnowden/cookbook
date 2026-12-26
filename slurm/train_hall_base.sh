#!/usr/bin/env bash
#SBATCH --job-name=hall-mmbert-base
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-hall-base-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} hallucination_guard/train.py \
  --base-model jhu-clsp/mmBERT-base \
  --data-dir data/processed/hallucination_unified \
  --output-dir runs/mmbert-hallucination-guard-base \
  --max-length 1536 \
  --epochs 3 \
  --batch-size 24 \
  --grad-accum 2 \
  --lr 3e-5 \
  --seed 42
