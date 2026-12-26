#!/usr/bin/env bash
#SBATCH --job-name=eval-guard-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm-eval-guard-v2-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} prompt_guard/evaluate.py \
  --models \
    mmbert_guard_small=runs/mmbert-prompt-guard-small-v2/final_model \
    mmbert_guard_base=runs/mmbert-prompt-guard-base-v2/final_model \
    protectai_v2=protectai/deberta-v3-base-prompt-injection-v2 \
    horizon_small=Horizon-Labs/prompt-injection-guard-small \
    horizon_base=Horizon-Labs/prompt-injection-guard-base \
    wolf_defender=patronus-studio/wolf-defender-prompt-injection \
  --out evals/prompt_guard_v2_eval_results.json
