#!/bin/bash
#SBATCH --job-name=tox-guard
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
PYTHON="${PYTHON_BIN:-python3}"

$PYTHON -u toxicity_guard/train.py \
  --base-model "${BASE_MODEL}" \
  --data-dir data/processed/toxicity_unified \
  --output-dir "${OUT_DIR}" \
  --max-length 1024 \
  --epochs "${EPOCHS:-3.0}" \
  --batch-size "${BATCH_SIZE:-32}" \
  --grad-accum "${GRAD_ACCUM:-2}" \
  --lr "${LR:-3e-5}"
