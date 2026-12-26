#!/usr/bin/env bash
#SBATCH --job-name=eval-rerank
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm-eval-rerank-%j.out
set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
${PYTHON_BIN:-python3} reranker/evaluate.py \
  --models \
    mmbert_rerank_small=runs/mmbert-reranker-small/final_model \
    mmbert_rerank_base=runs/mmbert-reranker-base/final_model \
    bge_reranker_v2_m3=BAAI/bge-reranker-v2-m3 \
    gte_modernbert=Alibaba-NLP/gte-reranker-modernbert-base \
    horizon_rerank_small=Horizon-Labs/multilingual-reranker-small \
  --out evals/reranker_eval_results.json
