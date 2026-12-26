"""Generate publication-grade HF model card for Multilingual Long-Context Reranker and publish to ibrahima2222."""
import argparse
import json
import os
from pathlib import Path
from huggingface_hub import HfApi

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)


def build_readme(repo_id: str, variant: str, train_summary: dict, eval_data: dict, onnx_report: dict, model_key: str) -> str:
    params_m = round(train_summary["num_parameters"] / 1e6, 1)
    base_model = train_summary["base_model"]
    sibling_id = "ibrahima2222/mmbert-reranker-base" if variant == "small" else "ibrahima2222/mmbert-reranker-small"

    cols = [
        ("mmbert_rerank_small", "Ours small (141M)"),
        ("mmbert_rerank_base", "Ours base (307M)"),
        ("bge_reranker_v2_m3", "BGE-v2-m3 (568M)"),
        ("gte_modernbert", "GTE-ModernBERT (149M, EN)"),
        ("horizon_rerank_small", "Horizon small (141M, 384-tok)"),
    ]
    present = [(k, lbl) for k, lbl in cols if k in eval_data]
    header = "| Benchmark | " + " | ".join(lbl for _, lbl in present) + " |"
    sep = "|---|" + "|".join("---:" for _ in present) + "|"

    def row_beir(b_key, label):
        vals = [eval_data[k]["beir"][b_key]["ndcg10"] for k, _ in present]
        best = max(vals)
        return f"| {label} | " + " | ".join(f"**{v:.4f}**" if abs(v - best) < 1e-4 else f"{v:.4f}" for v in vals) + " |"

    def row_top(field, label, sub=None):
        vals = [eval_data[k][field][sub] if sub else eval_data[k][field] for k, _ in present]
        best = max(vals)
        return f"| {label} | " + " | ".join(f"**{v:.4f}**" if abs(v - best) < 1e-4 else f"{v:.4f}" for v in vals) + " |"

    bm25 = eval_data.get("bm25_baseline", {})
    bm25_note = ", ".join(f"{k}: {v['ndcg10']:.4f}" for k, v in bm25.items())

    table_md = "\n".join([
        header, sep,
        "| Parameters | " + " | ".join(f"{eval_data[k]['num_parameters']/1e6:.1f}M" for k, _ in present) + " |",
        row_beir("scifact", "BEIR SciFact — Zero-Shot NDCG@10"),
        row_beir("nfcorpus", "BEIR NFCorpus (Biomedical) — Zero-Shot NDCG@10"),
        row_beir("fiqa", "BEIR FiQA (Financial) — Zero-Shot NDCG@10"),
        row_top("beir_macro_ndcg10", "**BEIR 3-Set Zero-Shot Macro NDCG@10**"),
        row_top("mldr_13lang", "**MLDR 13-Language Long-Doc Pairwise Acc**", sub="pairwise_acc"),
    ])

    ours_mldr = eval_data[model_key]["mldr_13lang"]["per_language"]
    hor_mldr = eval_data.get("horizon_rerank_small", {}).get("mldr_13lang", {}).get("per_language", {})
    bge_mldr = eval_data.get("bge_reranker_v2_m3", {}).get("mldr_13lang", {}).get("per_language", {})
    lang_rows = []
    for lg, acc in sorted(ours_mldr.items()):
        h = f"{hor_mldr[lg]:.4f}" if lg in hor_mldr else "—"
        b = f"{bge_mldr[lg]:.4f}" if lg in bge_mldr else "—"
        lang_rows.append(f"| `{lg}` | **{acc:.4f}** | {h} | {b} |")
    lang_table = "\n".join(lang_rows)

    return f"""---
license: apache-2.0
language:
- multilingual
- en
- ar
- de
- es
- fr
- hi
- it
- ja
- ko
- pt
- ru
- th
- zh
- nl
- pl
- tr
- vi
- id
- uk
- sv
library_name: transformers
pipeline_tag: text-ranking
base_model: {base_model}
datasets:
- Horizon-Labs/multilingual-rerank-distill
- sentence-transformers/mldr
- sentence-transformers/msmarco-bm25
tags:
- reranker
- cross-encoder
- text-ranking
- rag
- retrieval
- sentence-transformers
- long-context
- mmbert
- modernbert
- multilingual
- onnx
- transformers.js
---

# {repo_id.split('/')[-1]} ({params_m}M)

A fast, open (**Apache-2.0**), **long-context (trained at 1,024 tokens, native 8,192 RoPE)** multilingual **Cross-Encoder Reranker** built on [`{base_model}`](https://huggingface.co/{base_model}).

Distilled from Qwen3-Reranker-4B soft probabilities across 40+ languages and jointly trained on **13-language long-document retrieval (`MLDR`)** and hard-negative **MS-MARCO** triplets. Requires **zero `trust_remote_code`**, works natively with `sentence-transformers` `CrossEncoder` and `transformers`, and ships with verified **FP32 + QUInt8 ONNX** exports.

## Benchmark Results (Zero-Shot BEIR + 13-Language Long-Doc MLDR)

BM25 top-50 candidate reranking on strictly unseen BEIR benchmarks (BM25 baselines: {bm25_note}) plus held-out 13-language long-document pairwise accuracy (`MLDR`):

{table_md}

### Per-Language Long-Document Ranking Accuracy (`MLDR` 13-Language Held-Out Test)

| Language | This Model | Horizon small (384-tok) | BGE-reranker-v2-m3 (568M) |
|---|---:|---:|---:|
{lang_table}

---

## Quickstart

### `sentence-transformers` `CrossEncoder`

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("{repo_id}", max_length=1024)
query = "What causes ozone depletion in the stratosphere?"
docs = [
    "Chlorofluorocarbons (CFCs) release chlorine atoms under UV light, catalytically destroying stratospheric ozone.",
    "The Eiffel Tower was built in Paris for the 1889 World's Fair.",
]
scores = reranker.predict([(query, d) for d in docs])
print(scores)
```

### Standard `transformers`

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "{repo_id}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

enc = tok([query]*len(docs), docs, padding=True, truncation="only_second", max_length=1024, return_tensors="pt")
with torch.no_grad():
    logits = model(**enc).logits.squeeze(-1)
    probs = torch.sigmoid(logits)
print(probs.tolist())
```

### ONNX Export & Latency

| Artifact | Size | Agreement vs PyTorch | CPU Latency (128 tok, 4 threads) |
|---|---:|---:|---:|
| `onnx/model.onnx` (FP32) | {onnx_report['fp32_size_mb']} MB | {onnx_report['fp32_agreement']*100:.2f}% | {onnx_report['cpu_128tok_fp32_ms']} ms |
| `onnx/model_quantized.onnx` (QUInt8) | {onnx_report['int8_size_mb']} MB | {onnx_report['int8_agreement']*100:.2f}% | {onnx_report['cpu_128tok_int8_ms']} ms |

---

## Training & Reproducibility

- **Base Model:** `{base_model}` ({params_m}M parameters) | **Sibling:** [`{sibling_id}`](https://huggingface.co/{sibling_id})
- **Training Data:** {train_summary['train_samples']:,} query-passage pairs (`Horizon-Labs/multilingual-rerank-distill` soft scores + `MLDR` 13-lang long docs + `msmarco-bm25` hard negatives; BEIR 100% unseen).
- **Reproducible Code:** [github.com/ibusnowden/cookbook](https://github.com/ibusnowden/cookbook).
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--variant", type=str, choices=["small", "base"], required=True)
    parser.add_argument("--model-key", type=str, required=True)
    parser.add_argument("--eval-json", type=str, default="evals/reranker_eval_results.json")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    run_dir = Path(args.run_dir)
    train_summary = json.loads((run_dir / "train_summary.json").read_text())
    eval_data = json.loads(Path(args.eval_json).read_text())
    onnx_report = json.loads((model_dir / "onnx" / "onnx_report.json").read_text())

    readme = build_readme(args.repo_id, args.variant, train_summary, eval_data, onnx_report, args.model_key)
    (model_dir / "README.md").write_text(readme, encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model",
        ignore_patterns=["training_args.bin", "*.log"], exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        ignore_patterns=["training_args.bin", "*.log"],
        commit_message=f"Publish {args.repo_id} (weights, tokenizer, FP32+INT8 ONNX, BEIR+MLDR card)",
    )
    print(f"Successfully published https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
