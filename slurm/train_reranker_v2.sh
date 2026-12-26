#!/bin/bash
#SBATCH --job-name=rerank-v2
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
PYTHON="${PYTHON_BIN:-python3}"

$PYTHON reranker/train_v2.py \
  --base-model "${BASE_MODEL}" \
  --data-dir data/processed/reranker_v2_listwise \
  --output-dir "${OUT_DIR}" \
  --max-length 1024 \
  --epochs "${EPOCHS:-1.5}" \
  --batch-size "${BATCH_SIZE:-4}" \
  --grad-accum "${GRAD_ACCUM:-4}" \
  --lr "${LR:-4e-5}"
