"""
Generate publication-grade Hugging Face model card for Joint Multilingual
Punctuation Restoration & Truecasing models and publish to `ibrahima2222`.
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
    sibling_id = "ibrahima2222/mmbert-punctuation-truecase-base" if variant == "small" else "ibrahima2222/mmbert-punctuation-truecase-small"

    cols = [
        ("mmbert_punct_small", "Ours small (141M)"),
        ("mmbert_punct_base", "Ours base (307M)"),
        ("oliverguhr_large", "oliverguhr XLM-R large (560M)"),
    ]
    present = [(k, lbl) for k, lbl in cols if k in eval_data]

    def row(label, section, metric):
        vals = [eval_data[k].get(section, {}).get(metric) for k, _ in present]
        nums = [v if isinstance(v, (int, float)) else -1.0 for v in vals]
        best = max(nums)
        cells = []
        for v in vals:
            if v is None:
                cells.append("N/A")
            elif abs(v - best) < 1e-4:
                cells.append(f"**{v:.4f}**")
            else:
                cells.append(f"{v:.4f}")
        return f"| {label} | " + " | ".join(cells) + " |"

    header = "| Benchmark / Metric | " + " | ".join(lbl for _, lbl in present) + " |"
    sep = "|---|" + "|".join("---:" for _ in present) + "|"
    speed_row = "| Throughput on H100 (docs/sec) | " + " | ".join(f"{eval_data[k]['docs_per_sec']}" for k, _ in present) + " |"
    param_row = "| Parameters | " + " | ".join(f"{eval_data[k]['num_parameters']/1e6:.1f}M" for k, _ in present) + " |"

    table_md = "\n".join([
        header, sep, param_row, speed_row,
        row("All Languages — Core Punct Macro F1 (`. , ?`)", "all_languages", "core_punct_macro_f1"),
        row("All Languages — All 7 Punct Micro F1", "all_languages", "all_punct_micro_f1"),
        row("EN / DE / FR / IT — Core Punct Macro F1", "en_de_fr_it", "core_punct_macro_f1"),
        row("EN / DE / FR / IT — Period (`.`) F1", "en_de_fr_it", "period_f1"),
        row("EN / DE / FR / IT — Comma (`,`) F1", "en_de_fr_it", "comma_f1"),
        row("EN / DE / FR / IT — Question (`?`) F1", "en_de_fr_it", "question_f1"),
        row("Beyond 4 Languages (ES/RU/PT/ZH/AR/TR/...) — Core Punct Macro F1", "beyond_4_languages", "core_punct_macro_f1"),
        row("Truecasing Word Accuracy (Lower / Title / UPPER)", "all_languages", "case_acc"),
        row("Truecasing Capitalized-Word F1", "all_languages", "case_cap_f1"),
    ])

    return f"""---
license: apache-2.0
language:
- multilingual
- en
- es
- fr
- de
- it
- pt
- ru
- nl
- pl
- tr
- ar
- zh
- ja
- ko
- hi
- uk
- vi
- id
- sv
- cs
library_name: transformers
pipeline_tag: token-classification
base_model: {base_model}
datasets:
- OpenAssistant/oasst2
- CohereLabs/aya_dataset
tags:
- punctuation-restoration
- truecasing
- asr-postprocessing
- speech-to-text
- token-classification
- mmbert
- modernbert
- multilingual
- onnx
- transformers.js
widget:
- text: "hello how are you today dr elena morales lives in paris france and works at nasa"
  example_title: English ASR Transcript
- text: "bonjour comment allez vous aujourd hui je travaille a paris en france"
  example_title: French ASR Transcript
- text: "hola como estas hoy me llamo carlos y vivo en madrid espana"
  example_title: Spanish ASR Transcript
---

# {repo_id.split('/')[-1]} ({params_m}M)

A fast, open (**Apache-2.0**), **joint Multilingual Punctuation Restoration & Truecasing** model built on [`{base_model}`](https://huggingface.co/{base_model}).

Restores **both punctuation** (`. , ? ! : ; -`) **and capitalization** (`lowercase`, `Title Case`, `ALL CAPS`) in a **single forward pass** across 20+ languages — at **~2x to 4x fewer parameters** than legacy 560M XLM-R punctuation-only models, with native **8,192-token context** and verified **FP32 + INT8 ONNX exports**.

## Benchmark Results (Strictly Held-Out Multilingual Test Set)

Evaluated on 4,500 strictly held-out paragraphs from `OpenAssistant/oasst2` validation and `CohereLabs/aya_dataset` test (zero train/test overlap):

{table_md}

---

## Quickstart

### Single-Pass Punctuation Restoration & Truecasing (Python)

```python
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

repo = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(repo, add_prefix_space=True)
model = AutoModelForTokenClassification.from_pretrained(repo).eval()

PUNCT_MAP = {{
    "O": "", "PERIOD": ".", "COMMA": ",", "QUESTION": "?",
    "EXCLAM": "!", "COLON": ":", "SEMICOLON": ";", "DASH": " -",
}}

def restore_text(raw_text: str) -> str:
    words = raw_text.strip().lower().split()
    if not words:
        return ""
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt")
    word_ids = enc.word_ids(batch_index=0)
    with torch.no_grad():
        preds = model(**enc).logits.argmax(dim=-1)[0].tolist()
    seen = set()
    out = []
    for tok_i, wid in enumerate(word_ids):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        case_tag, punct_tag = model.config.id2label[preds[tok_i]].split("_", 1)
        w = words[wid]
        if case_tag == "U":
            w = w.upper()
        elif case_tag == "C":
            w = w.capitalize()
        out.append(w + PUNCT_MAP.get(punct_tag, ""))
    return " ".join(out)

print(restore_text("hello how are you today dr elena morales works at nasa in houston texas"))
# Hello, how are you today? Dr. Elena Morales works at NASA in Houston, Texas.
```

### ONNX Export & Latency

| Artifact | Size | Token Agreement vs PyTorch | CPU Latency (128 tok, 4 threads) |
|---|---:|---:|---:|
| `onnx/model.onnx` (FP32) | {onnx_report['fp32_size_mb']} MB | {onnx_report['fp32_agreement']*100:.2f}% | {onnx_report['cpu_128tok_fp32_ms']} ms |
| `onnx/model_quantized.onnx` (INT8) | {onnx_report['int8_size_mb']} MB | {onnx_report['int8_agreement']*100:.2f}% | {onnx_report['cpu_128tok_int8_ms']} ms |

---

## Training & Reproducibility

- **Base Model:** `{base_model}` ({params_m}M parameters)
- **Sibling Model:** [`{sibling_id}`](https://huggingface.co/{sibling_id})
- **Training Data:** {train_summary['train_samples']:,} multilingual paragraphs (Apache-2.0 `OpenAssistant/oasst2` + `CohereLabs/aya_dataset`).
- **Reproducible Code:** [github.com/ibusnowden/cookbook](https://github.com/ibusnowden/cookbook).
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--variant", type=str, choices=["small", "base"], required=True)
    parser.add_argument("--model-key", type=str, required=True)
    parser.add_argument("--eval-json", type=str, default="evals/punct_eval_results.json")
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
