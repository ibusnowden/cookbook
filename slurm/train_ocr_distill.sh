#!/bin/bash
#SBATCH --job-name=ocr-distill
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
PYTHON="${PYTHON_BIN:-python3}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

$PYTHON -u ocr_long_horizon/train_distill.py \
  --teacher-model runs/ocr-long-horizon-258m-v2/final_model \
  --data-dir data/processed/ocr_v2_hd \
  --output-dir "${OUT_DIR}" \
  --vision-layers "${VISION_LAYERS:-6}" \
  --text-layers "${TEXT_LAYERS:-6}" \
  --epochs "${EPOCHS:-3.0}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --grad-accum "${GRAD_ACCUM:-16}" \
  --lr "${LR:-3e-4}"
