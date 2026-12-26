"""Publish Multilingual NLI & Zero-Shot Classification models to ibrahima2222."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi


def build_readme(repo_id: str, variant: str, train_summary: dict, eval_data: dict, onnx_report: dict, model_key: str) -> str:
    params_m = round(train_summary["num_parameters"] / 1e6, 1)
    base_model = train_summary["base_model"]
    sibling_id = "ibrahima2222/mmbert-zeroshot-nli-base" if variant == "small" else "ibrahima2222/mmbert-zeroshot-nli-small"

    cols = [
        ("mmbert_nli_small", "Ours small (141M)"),
        ("mmbert_nli_base", "Ours base (307M)"),
        ("mdeberta_xnli", "mDeBERTa-v3-XNLI (279M)"),
        ("xlmr_large_xnli", "XLM-R-Large-XNLI (560M)"),
        ("deberta_en_nli", "DeBERTa-v3-ANLI (184M, EN)"),
    ]
    present = [(k, lbl) for k, lbl in cols if k in eval_data]
    header = "| Benchmark (Accuracy) | " + " | ".join(lbl for _, lbl in present) + " |"
    sep = "|---|" + "|".join("---:" for _ in present) + "|"

    benches = [
        ("xnli_15lang_test", "XNLI 15-Language official test (6,000)"),
        ("mnli_mismatched_test", "MNLI Mismatched cross-genre (3,000)"),
        ("anli_test", "ANLI R1+R2+R3 Adversarial NLI test (3,200)"),
        ("wanli_test", "WANLI Reasoning NLI test (3,000)"),
    ]
    rows = ["| Parameters | " + " | ".join(f"{eval_data[k]['num_parameters']/1e6:.1f}M" for k, _ in present) + " |"]
    for bk, bl in benches:
        vals = [eval_data[k]["benchmarks"][bk]["accuracy"] for k, _ in present]
        best = max(vals)
        rows.append(f"| {bl} | " + " | ".join(f"**{v:.4f}**" if abs(v - best) < 1e-4 else f"{v:.4f}" for v in vals) + " |")
    m_vals = [eval_data[k]["macro_accuracy"] for k, _ in present]
    best_m = max(m_vals)
    rows.append("| **Macro Average Accuracy (4 benchmarks)** | " + " | ".join(f"**{v:.4f}**" if abs(v - best_m) < 1e-4 else f"{v:.4f}" for v in m_vals) + " |")
    table_md = "\n".join([header, sep] + rows)

    ours_lg = eval_data[model_key]["benchmarks"]["xnli_15lang_test"].get("per_language_acc", {})
    mdeb_lg = eval_data.get("mdeberta_xnli", {}).get("benchmarks", {}).get("xnli_15lang_test", {}).get("per_language_acc", {})
    xlmr_lg = eval_data.get("xlmr_large_xnli", {}).get("benchmarks", {}).get("xnli_15lang_test", {}).get("per_language_acc", {})
    lg_rows = []
    for lg, acc in sorted(ours_lg.items()):
        m = f"{mdeb_lg[lg]:.4f}" if lg in mdeb_lg else "—"
        x = f"{xlmr_lg[lg]:.4f}" if lg in xlmr_lg else "—"
        lg_rows.append(f"| `{lg}` | **{acc:.4f}** | {m} | {x} |")
    lg_table = "\n".join(lg_rows)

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
pipeline_tag: zero-shot-classification
base_model: {base_model}
datasets:
- nyu-mll/multi_nli
- facebook/xnli
- facebook/anli
- alisawuffles/WANLI
tags:
- zero-shot-classification
- nli
- natural-language-inference
- text-classification
- mmbert
- modernbert
- multilingual
- onnx
- transformers.js
---

# {repo_id.split('/')[-1]} ({params_m}M)

A fast, open (**Apache-2.0**), **15-language Zero-Shot Classifier & Natural Language Inference (NLI)** model built on [`{base_model}`](https://huggingface.co/{base_model}) with **1,024-token context** (native 8,192 RoPE) and verified **FP32 + QUInt8 ONNX** exports.

Drop-in compatible with Hugging Face `pipeline("zero-shot-classification")` (`0=entailment, 1=neutral, 2=contradiction`), trained jointly across `MNLI`, `XNLI` (15 languages), `ANLI` (R1–R3 adversarial), and `WANLI`.

## Benchmark Results (4 Strictly Held-Out Benchmarks)

{table_md}

### Per-Language Official Test Accuracy (`XNLI` 15 Languages)

| Language | This Model | mDeBERTa-v3-XNLI (279M) | XLM-R-Large-XNLI (560M) |
|---|---:|---:|---:|
{lg_table}

---

## Quickstart (`zero-shot-classification`)

```python
from transformers import pipeline

clf = pipeline("zero-shot-classification", model="{repo_id}")
res = clf(
    "La nouvelle mise à jour du serveur a réduit la latence de 40% en production.",
    candidate_labels=["software engineering", "finance", "healthcare", "sports"],
)
print(res)
```

### ONNX Export & Latency

| Artifact | Size | Agreement vs PyTorch | CPU Latency (128 tok, 4 threads) |
|---|---:|---:|---:|
| `onnx/model.onnx` (FP32) | {onnx_report['fp32_size_mb']} MB | {onnx_report['fp32_agreement']*100:.2f}% | {onnx_report['cpu_128tok_fp32_ms']} ms |
| `onnx/model_quantized.onnx` (QUInt8) | {onnx_report['int8_size_mb']} MB | {onnx_report['int8_agreement']*100:.2f}% | {onnx_report['cpu_128tok_int8_ms']} ms |

---

## Training & Reproducibility

- **Base Model:** `{base_model}` ({params_m}M parameters) | **Sibling:** [`{sibling_id}`](https://huggingface.co/{sibling_id})
- **Training Data:** {train_summary['train_samples']:,} NLI pairs (`MNLI` + `ANLI R1-R3` + `WANLI` + `XNLI` 15 languages; all test splits strictly held out).
- **Reproducible Code:** [github.com/ibusnowden/cookbook](https://github.com/ibusnowden/cookbook).
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--variant", choices=["small", "base"], required=True)
    parser.add_argument("--model-key", type=str, required=True)
    parser.add_argument("--eval-json", type=str, default="evals/nli_eval_results.json")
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
        commit_message=f"Publish {args.repo_id} (weights, tokenizer, FP32+INT8 ONNX, 4-benchmark zero-shot NLI card)",
    )
    print(f"Successfully published https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
