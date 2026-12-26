#!/usr/bin/env bash
#SBATCH --job-name=eval-punct
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm-eval-punct-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} punctuation_truecase/evaluate.py \
  --models \
    mmbert_punct_small=runs/mmbert-punctuation-truecase-small/final_model \
    mmbert_punct_base=runs/mmbert-punctuation-truecase-base/final_model \
    oliverguhr_large=oliverguhr/fullstop-punctuation-multilang-large \
  --out evals/punct_eval_results.json
