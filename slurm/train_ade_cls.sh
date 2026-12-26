#!/usr/bin/env bash
#SBATCH --job-name=ade-cls-both
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-ade-cls-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} health_events/train_cls.py \
  --base-model jhu-clsp/mmBERT-small \
  --output-dir runs/mmbert-adverse-drug-event-small \
  --epochs 5 --batch-size 32 --lr 5e-5 --seed 42
${PYTHON_BIN:-python3} health_events/train_cls.py \
  --base-model jhu-clsp/mmBERT-base \
  --output-dir runs/mmbert-adverse-drug-event-base \
  --epochs 5 --batch-size 32 --lr 3e-5 --seed 42
# Head-to-head biomedical incumbent baseline (PubMedBERT / BiomedBERT trained identically on same split!)
${PYTHON_BIN:-python3} health_events/train_cls.py \
  --base-model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
  --output-dir runs/biomedbert-ade-cls-baseline \
  --epochs 5 --batch-size 32 --lr 3e-5 --seed 42
