#!/usr/bin/env bash
#SBATCH --job-name=ocr-258m
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-ocr-258m-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} ocr_long_horizon/train.py \
  --base-model ibm-granite/granite-docling-258M \
  --data-dir data/processed/ocr_multilingual_32k \
  --output-dir runs/ocr-long-horizon-258m \
  --vision-layers 12 \
  --text-layers 30 \
  --max-length 4096 \
  --epochs 2 \
  --batch-size 4 \
  --grad-accum 8 \
  --lr 1.5e-4 \
  --seed 42
