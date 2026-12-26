#!/bin/bash
#SBATCH --job-name=ocr-v2
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
PYTHON="${PYTHON_BIN:-python3}"

$PYTHON -u ocr_long_horizon/train_v2.py \
  --base-model "${BASE_MODEL:-ibm-granite/granite-docling-258M}" \
  --data-dir "${DATA_DIR:-data/processed/ocr_v2_hd}" \
  --output-dir "${OUT_DIR}" \
  --vision-layers "${VISION_LAYERS:-12}" \
  --text-layers "${TEXT_LAYERS:-30}" \
  --longest-edge 1024 \
  --max-length 5120 \
  --epochs "${EPOCHS:-2.5}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --grad-accum "${GRAD_ACCUM:-16}" \
  --lr "${LR:-1.5e-4}"
