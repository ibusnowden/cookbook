#!/usr/bin/env bash
#SBATCH --job-name=rerank-mmbert-small
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-rerank-small-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} reranker/train.py \
  --base-model jhu-clsp/mmBERT-small \
  --data-dir data/processed/reranker_unified \
  --output-dir runs/mmbert-reranker-small \
  --max-length 1024 \
  --epochs 2 \
  --batch-size 32 \
  --grad-accum 2 \
  --lr 6e-5 \
  --seed 42
