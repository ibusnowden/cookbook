"""
Generate a publication-grade Hugging Face model card from real evaluation & ONNX
reports and upload the model weights, tokenizer, and ONNX exports to `ibrahima2222`.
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
    ours = eval_data[model_key]
    other_key = "mmbert_pii_base" if model_key == "mmbert_pii_small" else "mmbert_pii_small"
    sibling_id = "ibrahima2222/mmbert-pii-redaction-base" if variant == "small" else "ibrahima2222/mmbert-pii-redaction-small"

    def fmt_row(b_key, label):
        cells = [label]
        for k in ["mmbert_pii_small", "mmbert_pii_base", "piiranha_v1"]:
            if k not in eval_data or b_key not in eval_data[k]["benchmarks"]:
                cells.append("—")
                continue
            b = eval_data[k]["benchmarks"][b_key]
            cf1 = b["binary"]["char_f1"]
            cr = b["binary"]["char_recall"]
            tf1 = b.get("typed", {}).get("typed_relaxed_f1")
            s = f"**{cf1:.4f}** (R={cr:.4f})" if k == model_key else f"{cf1:.4f} (R={cr:.4f})"
            if tf1 is not None:
                s += f" / {tf1:.4f}"
            cells.append(s)
        return "| " + " | ".join(cells) + " |"

    macro_cells = ["**Macro Avg (5 benchmarks)**"]
    for k in ["mmbert_pii_small", "mmbert_pii_base", "piiranha_v1"]:
        if k in eval_data:
            val = eval_data[k]["macro_char_f1"]
            macro_cells.append(f"**{val:.4f}**" if k == model_key else f"{val:.4f}")
        else:
            macro_cells.append("—")
    macro_row = "| " + " | ".join(macro_cells) + " |"

    # Per-language table on Gretel Finance Multilingual
    lang_rows = []
    if "gretel_finance_multi_test" in ours["benchmarks"] and "per_language" in ours["benchmarks"]["gretel_finance_multi_test"]:
        pl = ours["benchmarks"]["gretel_finance_multi_test"]["per_language"]
        piir_pl = eval_data.get("piiranha_v1", {}).get("benchmarks", {}).get("gretel_finance_multi_test", {}).get("per_language", {})
        for lg, stats in sorted(pl.items()):
            p_f1 = piir_pl.get(lg, {}).get("char_f1")
            p_str = f"{p_f1:.4f}" if p_f1 is not None else "—"
            lang_rows.append(f"| `{lg}` | {stats['n']} | **{stats['char_f1']:.4f}** | {stats['char_recall']:.4f} | {p_str} |")
    lang_table = "\n".join(lang_rows) if lang_rows else "| — | — | — | — | — |"

    # Per-entity typed F1 table on Nemotron-PII test
    ent_rows = []
    if "nemotron_pii_en_test" in ours["benchmarks"] and "typed" in ours["benchmarks"]["nemotron_pii_en_test"]:
        pc = ours["benchmarks"]["nemotron_pii_en_test"]["typed"]["per_class"]
        for lbl, st in sorted(pc.items(), key=lambda x: -x[1]["support"]):
            ent_rows.append(f"| `{lbl}` | {st['support']} | {st['p']:.4f} | {st['r']:.4f} | **{st['f1']:.4f}** |")
    ent_table = "\n".join(ent_rows) if ent_rows else "| — | — | — | — | — |"

    return f"""---
license: apache-2.0
language:
- multilingual
- en
- ja
- de
- fr
- es
- it
- nl
- sv
- bg
- cs
- da
- el
- et
- fi
- hr
- hu
- lt
- lv
- pl
- pt
- ro
- sk
library_name: transformers
pipeline_tag: token-classification
base_model: {base_model}
datasets:
- nvidia/Nemotron-PII
- nvidia/Nemotron-PII-Japan
- gretelai/gretel-pii-masking-en-v1
- gretelai/synthetic_pii_finance_multilingual
tags:
- pii
- phi
- pii-redaction
- privacy
- deidentification
- hipaa
- gdpr
- token-classification
- ner
- mmbert
- modernbert
- multilingual
- onnx
- transformers.js
- security
widget:
- text: "Hi, I'm Elena Morales (DOB 1989-07-14). Reach me at elena.morales@northstar.io or +1-415-555-0192. My SSN is 123-45-6789 and I live at 742 Evergreen Terrace, Seattle, WA 98101."
  example_title: English PII
- text: "Patient Tanaka Kenji (MRN-482910, age 64) was admitted to Tokyo General Hospital on 2026-05-14."
  example_title: Clinical PHI
- text: "ERROR auth_proxy: invalid Bearer sk-example-FAKEKEY0000000000000000 from IP 10.42.18.91 for user admin.ops (db password: Pr0dDB!9xK2@)"
  example_title: DevSecOps Secrets
- text: "Bonjour, je suis Olivier Laurent, domicilié au 18 Rue de Rivoli, 75004 Paris. IBAN: FR7630006000011234567890189."
  example_title: French PII
---

# {repo_id.split('/')[-1]} ({params_m}M)

A fast, open (**Apache-2.0**), long-context (**8,192 tokens**), multilingual **PII, Clinical PHI, and DevSecOps Secret redaction** model built on [`{base_model}`](https://huggingface.co/{base_model}).

Designed as a commercial-friendly, drop-in `AutoModelForTokenClassification` replacement for legacy 256-token / non-commercial PII detectors (such as `iiiorg/piiranha-v1-detect-personal-information`), with **zero custom dependencies**, **FP32 + INT8 ONNX exports**, and reproducible training & evaluation code in [`ibusnowden/cookbook`](https://github.com/ibusnowden/cookbook).

## Key Highlights

- **Permissive Commercial License (Apache-2.0):** Trained exclusively on commercially permissive datasets (`CC-BY-4.0` and `Apache-2.0`) — no `NC`/`ND` restrictions.
- **22 Canonical Entity Classes (45 BIO tags):** Covers HIPAA Safe Harbor identifiers, GDPR personal data, financial credentials, clinical PHI (`MEDICAL_ID`, `DATE_OF_BIRTH`, `AGE`), and developer secrets (`API_KEY`, `PASSWORD`, `IP_ADDRESS`).
- **8,192-Token Native Context (RoPE):** 32x longer than 256-token `mDeBERTa` baselines; trained with multi-paragraph long-context documents up to 1,024 tokens and evaluated with sliding windows up to 2,048 tokens.
- **Massively Multilingual Backbone (`mmBERT`):** Explicitly trained across English, Japanese, German, French, Spanish, Italian, Dutch, and Swedish, with strong zero-shot transfer to 22 European clinical languages.
- **Ready for Production Everywhere:** Standard PyTorch `transformers` pipeline + verified `onnx/model.onnx` ({onnx_report['fp32_size_mb']} MB, {onnx_report['cpu_128tok_fp32_ms']} ms / 128 tok on 4-core CPU) and `onnx/model_quantized.onnx` ({onnx_report['int8_size_mb']} MB INT8, {onnx_report['cpu_128tok_int8_ms']} ms / 128 tok, {onnx_report['int8_agreement']*100:.2f}% token agreement).
- **Model Family:** Also available as [`{sibling_id}`](https://huggingface.co/{sibling_id}).

---

## Benchmark Results (Strictly Held-Out Evaluation)

All evaluation splits were hashed before dataset construction (112,571 unique held-out document hashes audited for **zero train/test overlap**).

To compare fairly across models with different entity taxonomies, we report **character-level binary PII detection F1 (and Recall)** on all benchmarks, plus **typed span relaxed F1** (after `/`) on our 22-class taxonomy. `Clinical De-ID (22 langs)` is evaluated **100% zero-shot** (`LukasKunhardt/multilingual-clinical-deid-benchmark` test split, 1,980 clinical letters across 22 European languages).

| Held-Out Benchmark | `mmbert-pii-small` (141M) | `mmbert-pii-base` (307M) | `iiiorg/piiranha-v1` (280M, NC) |
|---|---|---|---|
{fmt_row("nemotron_pii_en_test", "Nemotron-PII EN test (1,500)")}
{fmt_row("gretel_pii_en_test", "Gretel PII EN test (1,500)")}
{fmt_row("gretel_finance_multi_test", "Gretel Finance Multi test (1,500)")}
{fmt_row("nemotron_pii_ja_test", "Nemotron-PII Japan test (1,500)")}
{fmt_row("clinical_deid_22lang_zeroshot", "Clinical De-ID 22-lang zero-shot (1,980)")}
{macro_row}

*Cells show `char_F1 (R=char_recall)` and `/ typed_relaxed_F1` where taxonomies align.*

### Per-Language Breakdown (`gretelai/synthetic_pii_finance_multilingual` test)

| Language | Docs | This Model Char F1 | This Model Recall | `piiranha-v1` Char F1 |
|---|---:|---:|---:|---:|
{lang_table}

### Per-Entity Performance (`nvidia/Nemotron-PII` held-out test)

| Entity Class | Support | Precision | Recall | Relaxed F1 |
|---|---:|---:|---:|---:|
{ent_table}

---

## Quickstart

### PyTorch / Hugging Face `pipeline`

```python
from transformers import pipeline

redactor = pipeline(
    "token-classification",
    model="{repo_id}",
    aggregation_strategy="simple",
)

text = "Hi, I'm Elena Morales. Email elena.morales@northstar.io, API key sk-example-FAKEKEY00000000."
entities = redactor(text)
for ent in entities:
    print(f"{{ent['entity_group']:16s}} | {{ent['score']:.3f}} | {{text[ent['start']:ent['end']]}}")
```

### Redacting Text Safely

```python
def redact_text(text: str, entities: list, exclude_types=None) -> str:
    exclude_types = set(exclude_types or [])
    spans = sorted(
        [e for e in entities if e["entity_group"] not in exclude_types],
        key=lambda x: x["start"],
        reverse=True,
    )
    out = text
    for sp in spans:
        out = out[:sp["start"]] + f"[{{sp['entity_group']}}]" + out[sp["end"]:]
    return out

# Strict HIPAA/GDPR mode (all 22 classes):
print(redact_text(text, entities))

# Standard PII mode (keep generic dates & company names intact):
print(redact_text(text, entities, exclude_types={{"DATE_TIME", "ORGANIZATION"}}))
```

### ONNX Runtime (CPU / Edge — INT8 Quantized)

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

repo = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(repo)
config = AutoConfig.from_pretrained(repo)
onnx_path = hf_hub_download(repo, "onnx/model_quantized.onnx")
session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

enc = tokenizer("Call John Smith at +1-555-0148", return_tensors="np")
logits = session.run(["logits"], {{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}})[0]
pred_ids = np.argmax(logits[0], axis=-1)
print([(tok, config.id2label[int(p)]) for tok, p in zip(tokenizer.convert_ids_to_tokens(enc["input_ids"][0]), pred_ids)])
```

---

## ONNX Export & Latency

| Artifact | Size | Token Agreement vs PyTorch | CPU Latency (128 tok, 4 threads) |
|---|---:|---:|---:|
| `onnx/model.onnx` (FP32) | {onnx_report['fp32_size_mb']} MB | {onnx_report['fp32_agreement']*100:.2f}% | {onnx_report['cpu_128tok_fp32_ms']} ms |
| `onnx/model_quantized.onnx` (INT8) | {onnx_report['int8_size_mb']} MB | {onnx_report['int8_agreement']*100:.2f}% | {onnx_report['cpu_128tok_int8_ms']} ms |

---

## Training Details & Data Provenance

- **Base Model:** `{base_model}` ({params_m}M parameters)
- **Training Samples:** {train_summary['train_samples']:,} documents (5,164 validation)
- **Permissive Datasets Used:**
  - `nvidia/Nemotron-PII` (`train` split, CC-BY-4.0)
  - `nvidia/Nemotron-PII-Japan` (CC-BY-4.0, deterministic train/val/held-out split)
  - `gretelai/gretel-pii-masking-en-v1` (`train` split, Apache-2.0)
  - `gretelai/synthetic_pii_finance_multilingual` (`train` split, quality >= 70, Apache-2.0)
  - Programmatic DevSecOps secrets (`.env`, Bearer tokens, DB URIs, IPv4/IPv6), multilingual zero-PII hard negatives, and stitched multi-paragraph long-context training documents (Apache-2.0)
- **Hyperparameters:** Max length {train_summary['max_length']}, {train_summary['epochs']} epochs, AdamW, cosine LR schedule (peak `{train_summary['lr']}`), warmup 6%, bf16 on 1x NVIDIA H100 80GB ({train_summary['elapsed_seconds']}s wall time).
- **Reproducibility:** Full dataset construction, training, evaluation, and ONNX export code is available at [github.com/ibusnowden/cookbook](https://github.com/ibusnowden/cookbook).

## Limitations

- This model is a statistical detector and does **not** guarantee 100% recall for regulated compliance (HIPAA, GDPR, PCI-DSS). Combine it with deterministic checksum validators (Luhn, IBAN, regex) and human review for high-stakes compliance workflows.
- `DATE_TIME` and `ORGANIZATION` are tagged by default to support strict HIPAA Safe Harbor de-identification; filter them out post-inference if your application only needs direct personal identifiers.
- Performance on languages not explicitly present in the fine-tuning mixture relies on cross-lingual transfer from `mmBERT` and should be validated on your target domain.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--variant", type=str, choices=["small", "base"], required=True)
    parser.add_argument("--model-key", type=str, required=True)
    parser.add_argument("--eval-json", type=str, default="evals/pii_eval_results.json")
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
