"""Publish Adverse Drug Event (ADE) Health-Event Classifier & Extractor models to ibrahima2222."""
import argparse
import json
import os
from pathlib import Path
from huggingface_hub import HfApi

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)


def build_cls_readme(repo_id, variant, summaries, onnx_report):
    ours = summaries[variant]
    params_m = round(ours["num_parameters"] / 1e6, 1)
    base_model = ours["base_model"]
    sibling_id = "ibrahima2222/mmbert-adverse-drug-event-base" if variant == "small" else "ibrahima2222/mmbert-adverse-drug-event-small"

    rows = []
    for k, label in [
        ("small", "Ours `mmbert-adverse-drug-event-small` (141M, 8k ctx, multilingual)"),
        ("base", "Ours `mmbert-adverse-drug-event-base` (307M, 8k ctx, multilingual)"),
        ("biomedbert", "`BiomedBERT / PubMedBERT` baseline (110M, 512 ctx, English-only)"),
    ]:
        if k not in summaries:
            continue
        tm = summaries[k]["test_metrics"]
        rows.append(f"| {label} | {tm['test_f1']:.4f} | {tm['test_precision']:.4f} | {tm['test_recall']:.4f} | {tm['test_roc_auc']:.4f} | {tm['test_accuracy']:.4f} |")
    table = "\n".join(rows)

    return f"""---
license: apache-2.0
language:
- en
- multilingual
library_name: transformers
pipeline_tag: text-classification
base_model: {base_model}
datasets:
- SetFit/ade_corpus_v2_classification
- ade-benchmark-corpus/ade_corpus_v2
tags:
- biomedical
- pharmacovigilance
- adverse-drug-events
- health-events
- clinical-nlp
- healthcare
- mmbert
- modernbert
- onnx
- transformers.js
widget:
- text: "Intravenous azithromycin-induced ototoxicity was observed 48 hours after initiating therapy."
  example_title: Adverse Drug Event
- text: "The patient completed a 10-day course of amoxicillin with full resolution of symptoms and no complications."
  example_title: No ADE
---

# {repo_id.split('/')[-1]} ({params_m}M)

An open (**Apache-2.0**), fast, long-context (**8,192 tokens**) **Pharmacovigilance & Adverse Drug Event (ADE) Health-Event Detector** built on [`{base_model}`](https://huggingface.co/{base_model}).

Detects whether biomedical literature, clinical notes, or patient safety reports describe an **Adverse Drug Event (`ADVERSE_DRUG_EVENT`)** vs. non-ADE medical text (`NO_ADE`). Trained strictly on the public **ADE-Corpus-v2** benchmark (strictly public open-access literature) with verified **FP32 + QUInt8 ONNX** exports.

## Benchmark Results (`SetFit/ade_corpus_v2_classification` Official Held-Out Test, 5,879 Sentences)

Trained and evaluated under identical splits and hyperparameters alongside `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` (PubMedBERT):

| Model | Test F1 | Precision | Recall | ROC-AUC | Accuracy |
|---|---:|---:|---:|---:|---:|
{table}

---

## Quickstart

```python
from transformers import pipeline

ade_detector = pipeline("text-classification", model="{repo_id}")
print(ade_detector("Intravenous azithromycin-induced ototoxicity developed within 48 hours."))
# [{{'label': 'ADVERSE_DRUG_EVENT', 'score': 0.99...}}]
```

### ONNX Export & Latency

| Artifact | Size | Parity vs PyTorch | CPU Latency (128 tok, 4 threads) |
|---|---:|---:|---:|
| `onnx/model.onnx` (FP32) | {onnx_report['fp32_size_mb']} MB | {onnx_report['fp32_agreement']*100:.2f}% | {onnx_report['cpu_128tok_fp32_ms']} ms |
| `onnx/model_quantized.onnx` (QUInt8) | {onnx_report['int8_size_mb']} MB | {onnx_report['int8_agreement']*100:.2f}% | {onnx_report['cpu_128tok_int8_ms']} ms |

- **Sibling Model:** [`{sibling_id}`](https://huggingface.co/{sibling_id}) | **Span Extractor:** [`ibrahima2222/mmbert-ade-extractor-base`](https://huggingface.co/ibrahima2222/mmbert-ade-extractor-base)
- **Reproducible Code:** [github.com/ibusnowden/cookbook](https://github.com/ibusnowden/cookbook)

## Disclaimer
Intended for research, pharmacovigilance triage, and literature mining — not a substitute for licensed clinical judgment or regulatory medical device certification.
"""


def build_ner_readme(repo_id, variant, summaries, onnx_report):
    ours = summaries[variant]
    params_m = round(ours["num_parameters"] / 1e6, 1)
    base_model = ours["base_model"]
    sibling_id = "ibrahima2222/mmbert-ade-extractor-base" if variant == "small" else "ibrahima2222/mmbert-ade-extractor-small"

    rows = []
    for k, label in [
        ("small", "Ours `mmbert-ade-extractor-small` (141M, 8k ctx, multilingual)"),
        ("base", "Ours `mmbert-ade-extractor-base` (307M, 8k ctx, multilingual)"),
        ("biomedbert", "`BiomedBERT / PubMedBERT` baseline (110M, 512 ctx, English-only)"),
    ]:
        if k not in summaries:
            continue
        tm = summaries[k]["test_metrics"]
        rows.append(f"| {label} | {tm['test_entity_f1']:.4f} | {tm['test_drug_f1']:.4f} | {tm['test_adverse_effect_f1']:.4f} | {tm['test_entity_precision']:.4f} | {tm['test_entity_recall']:.4f} |")
    table = "\n".join(rows)

    return f"""---
license: apache-2.0
language:
- en
- multilingual
library_name: transformers
pipeline_tag: token-classification
base_model: {base_model}
datasets:
- ade-benchmark-corpus/ade_corpus_v2
tags:
- biomedical-ner
- pharmacovigilance
- adverse-drug-events
- health-events
- drug-extraction
- token-classification
- ner
- mmbert
- modernbert
- onnx
- transformers.js
widget:
- text: "Intravenous azithromycin-induced ototoxicity resolved after discontinuing the medication."
  example_title: Drug & Adverse Effect Extraction
- text: "After 3 weeks of carbamazepine therapy, the patient developed severe Stevens-Johnson syndrome and hepatotoxicity."
  example_title: Multi-Effect Extraction
---

# {repo_id.split('/')[-1]} ({params_m}M)

An open (**Apache-2.0**), long-context (**8,192 tokens**) **Drug & Adverse-Effect Span Extractor (`DRUG`, `ADVERSE_EFFECT`)** built on [`{base_model}`](https://huggingface.co/{base_model}).

Trained strictly on the public **ADE-Corpus-v2** (`Ade_corpus_v2_drug_ade_relation`) augmented with verified non-ADE biomedical sentences (strictly public open-access literature) so it extracts exact drug and adverse-effect spans while avoiding false positives on clean clinical text.

## Benchmark Results (Held-Out Test Split, 1,140 Sentences Including 500 Non-ADE Hard Negatives)

Strict exact-match `seqeval` entity F1 on identical held-out splits alongside `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` (PubMedBERT):

| Model | Overall Entity F1 | `DRUG` F1 | `ADVERSE_EFFECT` F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
{table}

---

## Quickstart

```python
from transformers import pipeline

extractor = pipeline("token-classification", model="{repo_id}", aggregation_strategy="simple")
text = "After 3 weeks of carbamazepine therapy, the patient developed severe Stevens-Johnson syndrome."
for ent in extractor(text):
    print(f"{{ent['entity_group']:15s}} | {{ent['score']:.3f}} | {{text[ent['start']:ent['end']]}}")
```

### ONNX Export & Latency

| Artifact | Size | Token Parity vs PyTorch | CPU Latency (128 tok, 4 threads) |
|---|---:|---:|---:|
| `onnx/model.onnx` (FP32) | {onnx_report['fp32_size_mb']} MB | {onnx_report['fp32_agreement']*100:.2f}% | {onnx_report['cpu_128tok_fp32_ms']} ms |
| `onnx/model_quantized.onnx` (QUInt8) | {onnx_report['int8_size_mb']} MB | {onnx_report['int8_agreement']*100:.2f}% | {onnx_report['cpu_128tok_int8_ms']} ms |

- **Sibling Model:** [`{sibling_id}`](https://huggingface.co/{sibling_id}) | **Sentence Classifier:** [`ibrahima2222/mmbert-adverse-drug-event-base`](https://huggingface.co/ibrahima2222/mmbert-adverse-drug-event-base)
- **Reproducible Code:** [github.com/ibusnowden/cookbook](https://github.com/ibusnowden/cookbook)
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["cls", "ner"], required=True)
    args = parser.parse_args()

    runs = Path("runs")
    if args.task == "cls":
        paths = {
            "small": runs / "mmbert-adverse-drug-event-small",
            "base": runs / "mmbert-adverse-drug-event-base",
            "biomedbert": runs / "biomedbert-ade-cls-baseline",
        }
        repo_prefix = "ibrahima2222/mmbert-adverse-drug-event"
        builder = build_cls_readme
    else:
        paths = {
            "small": runs / "mmbert-ade-extractor-small",
            "base": runs / "mmbert-ade-extractor-base",
            "biomedbert": runs / "biomedbert-ade-ner-baseline",
        }
        repo_prefix = "ibrahima2222/mmbert-ade-extractor"
        builder = build_ner_readme

    summaries = {k: json.loads((p / "train_summary.json").read_text()) for k, p in paths.items() if (p / "train_summary.json").exists()}
    # Save consolidated eval JSON
    eval_out = Path(f"evals/ade_{args.task}_eval_results.json")
    eval_out.write_text(json.dumps(summaries, indent=2))

    api = HfApi()
    for variant in ["small", "base"]:
        model_dir = paths[variant] / "final_model"
        onnx_report = json.loads((model_dir / "onnx" / "onnx_report.json").read_text())
        repo_id = f"{repo_prefix}-{variant}"
        readme = builder(repo_id, variant, summaries, onnx_report)
        (model_dir / "README.md").write_text(readme, encoding="utf-8")
        api.create_repo(repo_id=repo_id, repo_type="model",
        ignore_patterns=["training_args.bin", "*.log"], exist_ok=True)
        api.upload_folder(
            folder_path=str(model_dir),
            repo_id=repo_id,
            repo_type="model",
        ignore_patterns=["training_args.bin", "*.log"],
            commit_message=f"Publish {repo_id} (weights, tokenizer, FP32+INT8 ONNX, benchmark card)",
        )
        print(f"Successfully published https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
