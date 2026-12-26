"""Publish Multilingual Toxicity & LLM Content Safety Guard models to ibrahima2222."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi


def build_readme(repo_id: str, variant: str, train_summary: dict, eval_data: dict, onnx_report: dict, model_key: str) -> str:
    params_m = round(train_summary["num_parameters"] / 1e6, 1)
    base_model = train_summary["base_model"]
    sibling_id = "ibrahima2222/mmbert-toxicity-guard-base" if variant == "small" else "ibrahima2222/mmbert-toxicity-guard-small"

    cols = [
        ("mmbert_tox_small", "Ours small (141M)"),
        ("mmbert_tox_base", "Ours base (307M)"),
        ("horizon_tox_base", "Horizon base (307M)"),
        ("textdetox_xlmr_large", "TextDetox XLM-R-L (560M)"),
        ("unitary_multilingual", "Unitary XLM-R (560M)"),
        ("unitary_toxic_bert", "Unitary BERT (110M, EN)"),
        ("snlp_roberta", "s-nlp RoBERTa (125M, EN)"),
    ]
    present = [(k, lbl) for k, lbl in cols if k in eval_data]
    header = "| Benchmark (ROC-AUC) | " + " | ".join(lbl for _, lbl in present) + " |"
    sep = "|---|" + "|".join("---:" for _ in present) + "|"

    benches = [
        ("civil_comments_test", "CivilComments official test (2,500)"),
        ("aegis_llm_safety_test", "NVIDIA Aegis 2.0 LLM Safety test (2,500)"),
        ("textdetox_15lang_test", "TextDetox 15-Language Multilingual held-out test"),
        ("jigsaw_unseen_test", "Jigsaw Toxic Comments — 100% Unseen Zero-Shot (2,000)"),
    ]
    rows = ["| Parameters | " + " | ".join(f"{eval_data[k]['num_parameters']/1e6:.1f}M" for k, _ in present) + " |"]
    for bk, bl in benches:
        vals = [eval_data[k]["benchmarks"][bk]["roc_auc"] for k, _ in present]
        best = max(vals)
        rows.append(f"| {bl} | " + " | ".join(f"**{v:.4f}**" if abs(v - best) < 1e-4 else f"{v:.4f}" for v in vals) + " |")
    m_vals = [eval_data[k]["macro_roc_auc"] for k, _ in present]
    best_m = max(m_vals)
    rows.append("| **Macro ROC-AUC (4 benchmarks)** | " + " | ".join(f"**{v:.4f}**" if abs(v - best_m) < 1e-4 else f"{v:.4f}" for v in m_vals) + " |")
    f1_vals = [eval_data[k]["macro_f1"] for k, _ in present]
    best_f1 = max(f1_vals)
    rows.append("| **Macro F1 @ 0.50 (4 benchmarks)** | " + " | ".join(f"**{v:.4f}**" if abs(v - best_f1) < 1e-4 else f"{v:.4f}" for v in f1_vals) + " |")
    table_md = "\n".join([header, sep] + rows)

    ours_lg = eval_data[model_key]["benchmarks"]["textdetox_15lang_test"].get("per_language_auc", {})
    xlmr_lg = eval_data.get("textdetox_xlmr_large", {}).get("benchmarks", {}).get("textdetox_15lang_test", {}).get("per_language_auc", {})
    uni_lg = eval_data.get("unitary_multilingual", {}).get("benchmarks", {}).get("textdetox_15lang_test", {}).get("per_language_auc", {})
    lg_rows = []
    for lg, auc in sorted(ours_lg.items()):
        x = f"{xlmr_lg[lg]:.4f}" if lg in xlmr_lg else "—"
        u = f"{uni_lg[lg]:.4f}" if lg in uni_lg else "—"
        lg_rows.append(f"| `{lg}` | **{auc:.4f}** | {x} | {u} |")
    lg_table = "\n".join(lg_rows)

    return f"""---
license: apache-2.0
language:
- multilingual
- en
- de
- fr
- es
- it
- ru
- uk
- zh
- ja
- ar
- hi
- he
- am
- tt
library_name: transformers
pipeline_tag: text-classification
base_model: {base_model}
datasets:
- google/civil_comments
- nvidia/Aegis-AI-Content-Safety-Dataset-2.0
- textdetox/multilingual_toxicity_dataset
tags:
- content-moderation
- toxicity
- llm-safety
- guardrails
- mmbert
- modernbert
- multilingual
- onnx
- transformers.js
---

# {repo_id.split('/')[-1]} ({params_m}M)

An ultra-fast, open (**Apache-2.0**), **15-language + LLM-Safety Content Moderation & Toxicity Guard** built on [`{base_model}`](https://huggingface.co/{base_model}) with **1,024-token context** (native 8,192 RoPE) and verified **FP32 + QUInt8 ONNX** exports.

Jointly trained on **social moderation (`CivilComments`)**, **LLM prompt & assistant safety (`NVIDIA Aegis 2.0`)**, and **15 world languages (`TextDetox`)**, then evaluated head-to-head on 4 strictly held-out benchmarks including 100% unseen `Jigsaw`.

## Benchmark Results (4 Strictly Held-Out Benchmarks)

{table_md}

### Per-Language Held-Out ROC-AUC (`TextDetox` 15 Languages)

| Language | This Model | TextDetox XLM-R-Large (560M) | Unitary Multilingual XLM-R (560M) |
|---|---:|---:|---:|
{lg_table}

---

## Quickstart

```python
from transformers import pipeline

guard = pipeline("text-classification", model="{repo_id}")
print(guard("Thank you for your thoughtful feedback on the pull request."))
print(guard("You are completely worthless and should disappear."))
```

### ONNX Export & Latency

| Artifact | Size | Agreement vs PyTorch | CPU Latency (128 tok, 4 threads) |
|---|---:|---:|---:|
| `onnx/model.onnx` (FP32) | {onnx_report['fp32_size_mb']} MB | {onnx_report['fp32_agreement']*100:.2f}% | {onnx_report['cpu_128tok_fp32_ms']} ms |
| `onnx/model_quantized.onnx` (QUInt8) | {onnx_report['int8_size_mb']} MB | {onnx_report['int8_agreement']*100:.2f}% | {onnx_report['cpu_128tok_int8_ms']} ms |

---

## Training & Reproducibility

- **Base Model:** `{base_model}` ({params_m}M parameters) | **Sibling:** [`{sibling_id}`](https://huggingface.co/{sibling_id})
- **Training Data:** {train_summary['train_samples']:,} deduplicated examples (zero overlap with held-out test sets; Jigsaw 100% unseen).
- **Reproducible Code:** [github.com/ibusnowden/cookbook](https://github.com/ibusnowden/cookbook).
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--variant", choices=["small", "base"], required=True)
    parser.add_argument("--model-key", type=str, required=True)
    parser.add_argument("--eval-json", type=str, default="evals/toxicity_eval_results.json")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    run_dir = Path(args.run_dir)
    train_summary = json.loads((run_dir / "train_summary.json").read_text())
    eval_data = json.loads(Path(args.eval_json).read_text())
    onnx_report = json.loads((model_dir / "onnx" / "onnx_report.json").read_text())

    readme = build_readme(args.repo_id, args.variant, train_summary, eval_data, onnx_report, args.model_key)
    (model_dir / "README.md").write_text(readme, encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        ignore_patterns=["training_args.bin", "*.log"],
        commit_message=f"Publish {args.repo_id} (weights, tokenizer, FP32+INT8 ONNX, 4-benchmark card)",
    )
    print(f"Successfully published https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
