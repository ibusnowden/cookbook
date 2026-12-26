"""
Generate a publication-grade Hugging Face model card for Multilingual RAG
Hallucination & Faithfulness Guard and push to `ibrahima2222`.
"""
import argparse
import json
import os
from pathlib import Path
from huggingface_hub import HfApi

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)


def build_readme(repo_id: str, variant: str, train_summary: dict, eval_data: dict, onnx_report: dict, model_key: str) -> str:
    params_m = round(train_summary["num_parameters"] / 1e6, 1)
    base_model = train_summary["base_model"]
    sibling_id = "ibrahima2222/mmbert-hallucination-guard-base" if variant == "small" else "ibrahima2222/mmbert-hallucination-guard-small"

    col_keys = [
        ("mmbert_hall_small", "Ours small (141M)"),
        ("mmbert_hall_base", "Ours base (307M)"),
        ("vectara_hhem", "Vectara HHEM-2.1"),
        ("horizon_hall_base", "Horizon Hallucination (308M)"),
    ]
    present = [(k, lbl) for k, lbl in col_keys if k in eval_data]
    header = "| Held-Out Benchmark (ROC-AUC / Acc) | " + " | ".join(lbl for _, lbl in present) + " |"
    sep = "|---|" + "|".join("---:" for _ in present) + "|"

    rows = []
    for b_key, b_label in [
        ("ragtruth_test", "RAGTruth test (2,700 — real LLM RAG)"),
        ("halueval_test", "HaluEval held-out test (3,000 — QA/Dial/Sum)"),
        ("xnli_15lang_test", "XNLI 15-language faithfulness test (3,000)"),
    ]:
        vals = []
        raw = [eval_data[k]["benchmarks"].get(b_key, {}).get("roc_auc", -1.0) for k, _ in present]
        best = max(raw)
        for (k, _), r_auc in zip(present, raw):
            b = eval_data[k]["benchmarks"].get(b_key)
            if not b:
                vals.append("—")
            else:
                s = f"{b['roc_auc']:.4f} / {b['accuracy']:.4f}"
                vals.append(f"**{s}**" if abs(r_auc - best) < 1e-4 else s)
        rows.append(f"| {b_label} | " + " | ".join(vals) + " |")

    m_vals = [eval_data[k]["macro_roc_auc"] for k, _ in present]
    best_m = max(m_vals)
    rows.append("| **Macro Average ROC-AUC** | " + " | ".join(f"**{v:.4f}**" if abs(v - best_m) < 1e-4 else f"{v:.4f}" for v in m_vals) + " |")
    table_md = "\n".join([header, sep] + rows)

    # Per-language XNLI table for our model vs Vectara
    ours_xnli = eval_data.get(model_key, {}).get("benchmarks", {}).get("xnli_15lang_test", {}).get("subgroups", {})
    vec_xnli = eval_data.get("vectara_hhem", {}).get("benchmarks", {}).get("xnli_15lang_test", {}).get("subgroups", {})
    lang_rows = []
    for lg, st in sorted(ours_xnli.items()):
        v_auc = vec_xnli.get(lg, {}).get("roc_auc")
        v_str = f"{v_auc:.4f}" if v_auc is not None else "—"
        lang_rows.append(f"| `{lg}` | **{st['roc_auc']:.4f}** | {st['accuracy']:.4f} | {v_str} |")
    lang_table = "\n".join(lang_rows) if lang_rows else "| — | — | — | — |"

    return f"""---
license: apache-2.0
language:
- multilingual
- en
- ar
- bg
- de
- el
- es
- fr
- hi
- ru
- sw
- th
- tr
- ur
- vi
- zh
library_name: transformers
pipeline_tag: text-classification
base_model: {base_model}
datasets:
- wandb/RAGTruth-processed
- pminervini/HaluEval
- facebook/xnli
tags:
- hallucination-detection
- faithfulness
- rag
- groundedness
- fact-checking
- nli
- guardrails
- mmbert
- modernbert
- multilingual
- onnx
- transformers.js
widget:
- text: "Context: The Apollo 11 mission landed on the Moon on July 20, 1969. Claim: Apollo 11 landed on the Moon in July 1969."
  example_title: Faithful Claim
- text: "Context: The Apollo 11 mission landed on the Moon on July 20, 1969. Claim: Apollo 11 landed on Mars in 1972."
  example_title: Hallucinated Claim
---

# {repo_id.split('/')[-1]} ({params_m}M)

A fast, open (**Apache-2.0**), long-context (**8,192 tokens**), multilingual **RAG Hallucination & Faithfulness Guard** built on [`{base_model}`](https://huggingface.co/{base_model}).

Given a `(context, claim)` sequence pair, it predicts whether the claim/response is **grounded in (`FAITHFUL`)** or **contradicts / fabricates beyond (`HALLUCINATED`)** the retrieved context. Unlike legacy English-only hallucination models, it requires **zero `trust_remote_code`**, handles **long RAG contexts**, supports **15+ languages out of the box**, and ships with verified **FP32 + INT8 ONNX exports**.

## Benchmark Results (Strictly Held-Out Evaluation)

{table_md}

### 15-Language Faithfulness Breakdown (`facebook/xnli` test)

| Language | This Model ROC-AUC | This Model Acc | Vectara HHEM ROC-AUC |
|---|---:|---:|---:|
{lang_table}

---

## Quickstart

### PyTorch / Hugging Face `transformers`

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "{repo_id}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

context = "Acme Corp reported Q4 revenue of $42.5 million, up 18% year-over-year."
claim_ok = "Acme Corp's Q4 revenue reached $42.5M, an 18% YoY increase."
claim_bad = "Acme Corp reported Q4 revenue of $95 million and acquired Beta Inc."

for claim in [claim_ok, claim_bad]:
    enc = tok(context, claim, truncation="only_first", max_length=1536, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    print(f"P(FAITHFUL)={{probs[1]:.4f}} | P(HALLUCINATED)={{probs[0]:.4f}} | {{claim}}")
```

### ONNX Export & Latency

| Artifact | Size | Agreement vs PyTorch | CPU Latency (128 tok, 4 threads) |
|---|---:|---:|---:|
| `onnx/model.onnx` (FP32) | {onnx_report['fp32_size_mb']} MB | {onnx_report['fp32_agreement']*100:.2f}% | {onnx_report['cpu_128tok_fp32_ms']} ms |
| `onnx/model_quantized.onnx` (INT8) | {onnx_report['int8_size_mb']} MB | {onnx_report['int8_agreement']*100:.2f}% | {onnx_report['cpu_128tok_int8_ms']} ms |

---

## Training & Reproducibility

- **Base Model:** `{base_model}` ({params_m}M parameters)
- **Sibling Model:** [`{sibling_id}`](https://huggingface.co/{sibling_id})
- **Training Data:** {train_summary['train_samples']:,} pairs from `RAGTruth` train, `HaluEval` (QA, Dialogue, Summarization), and `XNLI` (15 languages), with strict held-out test separation.
- **Reproducible Code:** [github.com/ibusnowden/cookbook](https://github.com/ibusnowden/cookbook).
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--variant", type=str, choices=["small", "base"], required=True)
    parser.add_argument("--model-key", type=str, required=True)
    parser.add_argument("--eval-json", type=str, default="evals/hallucination_eval_results.json")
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
        commit_message=f"Publish {args.repo_id} (weights, tokenizer, FP32+INT8 ONNX, benchmark card)",
    )
    print(f"Successfully published https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
