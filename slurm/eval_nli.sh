#!/bin/bash
#SBATCH --job-name=eval-nli
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
PYTHON="${PYTHON_BIN:-python3}"

$PYTHON -u nli_zeroshot/evaluate.py \
  --models \
    mmbert_nli_small=runs/mmbert-zeroshot-nli-small/final_model \
    mmbert_nli_base=runs/mmbert-zeroshot-nli-base/final_model \
    mdeberta_xnli=MoritzLaurer/mDeBERTa-v3-base-mnli-xnli \
    xlmr_large_xnli=joeddav/xlm-roberta-large-xnli \
    deberta_en_nli=MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli \
  --out evals/nli_eval_results.json
