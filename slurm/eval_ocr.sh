#!/usr/bin/env bash
#SBATCH --job-name=eval-ocr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-eval-ocr-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} ocr_long_horizon/evaluate.py \
  --models \
    ocr_100m=runs/ocr-long-horizon-100m/final_model \
    ocr_258m=runs/ocr-long-horizon-258m/final_model \
    granite_docling_258m=ibm-granite/granite-docling-258M \
    smolvlm_256m=HuggingFaceTB/SmolVLM-256M-Instruct \
  --pages-per-script 12 \
  --out evals/ocr_eval_results.json
