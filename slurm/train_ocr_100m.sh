#!/usr/bin/env bash
#SBATCH --job-name=ocr-100m
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-ocr-100m-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} ocr_long_horizon/train.py \
  --base-model ibm-granite/granite-docling-258M \
  --data-dir data/processed/ocr_multilingual_32k \
  --output-dir runs/ocr-long-horizon-100m \
  --vision-layers 4 \
  --text-layers 5 \
  --max-length 4096 \
  --epochs 3 \
  --batch-size 4 \
  --grad-accum 8 \
  --lr 3e-4 \
  --seed 42
