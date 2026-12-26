#!/bin/bash
#SBATCH --job-name=eval-tox
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
PYTHON="${PYTHON_BIN:-python3}"

$PYTHON -u toxicity_guard/evaluate.py \
  --models \
    mmbert_tox_small=runs/mmbert-toxicity-guard-small/final_model \
    mmbert_tox_base=runs/mmbert-toxicity-guard-base/final_model \
    horizon_tox_base=Horizon-Labs/multilingual-toxicity-base \
    textdetox_xlmr_large=textdetox/xlmr-large-toxicity-classifier-v2 \
    unitary_multilingual=unitary/multilingual-toxic-xlm-roberta \
    unitary_toxic_bert=unitary/toxic-bert \
    snlp_roberta=s-nlp/roberta_toxicity_classifier \
  --out evals/toxicity_eval_results.json
