#!/usr/bin/env bash
#SBATCH --job-name=eval-hall
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm-eval-hall-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} hallucination_guard/evaluate.py \
  --models \
    mmbert_hall_small=runs/mmbert-hallucination-guard-small/final_model \
    mmbert_hall_base=runs/mmbert-hallucination-guard-base/final_model \
    vectara_hhem=vectara/hallucination_evaluation_model \
    horizon_hall_base=Horizon-Labs/hallucination-guard-base \
  --out evals/hallucination_eval_results.json
