#!/usr/bin/env bash
#SBATCH --job-name=punct-mmbert-small
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-punct-small-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} punctuation_truecase/train.py \
  --base-model jhu-clsp/mmBERT-small \
  --data-dir data/processed/punct_unified \
  --output-dir runs/mmbert-punctuation-truecase-small \
  --max-length 512 \
  --epochs 3 \
  --batch-size 48 \
  --grad-accum 2 \
  --lr 8e-5 \
  --seed 42
