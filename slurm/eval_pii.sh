#!/usr/bin/env bash
#SBATCH --job-name=eval-pii
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm-eval-pii-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} pii_redaction/evaluate.py \
  --models \
    mmbert_pii_small=runs/mmbert-pii-redaction-small/final_model \
    mmbert_pii_base=runs/mmbert-pii-redaction-base/final_model \
    piiranha_v1=iiiorg/piiranha-v1-detect-personal-information \
  --max-per-set 1500 \
  --out evals/pii_eval_results.json
