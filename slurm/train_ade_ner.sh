#!/usr/bin/env bash
#SBATCH --job-name=ade-ner-both
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-ade-ner-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} health_events/train_ner.py \
  --base-model jhu-clsp/mmBERT-small \
  --output-dir runs/mmbert-ade-extractor-small \
  --epochs 6 --batch-size 32 --lr 6e-5 --seed 42
${PYTHON_BIN:-python3} health_events/train_ner.py \
  --base-model jhu-clsp/mmBERT-base \
  --output-dir runs/mmbert-ade-extractor-base \
  --epochs 6 --batch-size 32 --lr 4e-5 --seed 42
# Head-to-head biomedical incumbent baseline (BiomedBERT trained identically on same split!)
${PYTHON_BIN:-python3} health_events/train_ner.py \
  --base-model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
  --output-dir runs/biomedbert-ade-ner-baseline \
  --epochs 6 --batch-size 32 --lr 4e-5 --seed 42
