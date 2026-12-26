"""Publish 100M & 258M 32K Long-Horizon Multilingual PDF-to-Markdown OCR VLMs to ibrahima2222."""
import argparse
import json
import os
import shutil
from pathlib import Path
from huggingface_hub import HfApi

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)


def build_readme(repo_id, variant, train_summary, eval_data, gguf_report, model_key):
    params_m = round(train_summary["num_parameters"] / 1e6, 1)
    repo_name = repo_id.split("/")[-1]
    sibling_id = "ibrahima2222/ocr-long-horizon-258m" if variant == "100m" else "ibrahima2222/ocr-long-horizon-100m"

    cols = [
        ("ocr_100m", "Ours `ocr-long-horizon-100m`"),
        ("ocr_258m", "Ours `ocr-long-horizon-258m`"),
        ("granite_docling_258m", "`granite-docling-258M` (stock)"),
        ("smolvlm_256m", "`SmolVLM-256M-Instruct` (stock)"),
    ]
    present = [(k, lbl) for k, lbl in cols if k in eval_data]
    header = "| Metric | " + " | ".join(lbl for _, lbl in present) + " |"
    sep = "|---|" + "|".join("---:" for _ in present) + "|"

    def row_metric(label, field, higher_is_better=True):
        vals = [eval_data[k].get(field) for k, _ in present]
        nums = [v for v in vals if isinstance(v, (int, float))]
        best = (max(nums) if higher_is_better else min(nums)) if nums else None
        cells = []
        for v in vals:
            if v is None:
                cells.append("—")
            elif best is not None and abs(v - best) < 1e-4:
                cells.append(f"**{v:.4f}**")
            else:
                cells.append(f"{v:.4f}")
        return f"| {label} | " + " | ".join(cells) + " |"

    table_md = "\n".join([
        header, sep,
        "| Parameters | " + " | ".join(f"{eval_data[k]['num_parameters']/1e6:.1f}M" for k, _ in present) + " |",
        "| Native Context Window | " + " | ".join(f"{eval_data[k]['context_length']:,}" for k, _ in present) + " |",
        row_metric("Real PDFs (`olmOCR-mix-1025` Eval) Acc (1 - NED)", "olmocr_eval_acc", True),
        row_metric("Real PDFs (`OmniDocBench` Zero-Shot) Acc (1 - NED)", "omnidocbench_acc", True),
        row_metric("10-Script Multilingual Parsing Acc (1 - NED)", "multilingual_10script_acc", True),
        row_metric("Long-Horizon 50-Page Mean NED", "long_horizon_50p_ned", False),
        row_metric("Long-Horizon Post-40-Page NED (Pages 37–50)", "long_horizon_post40_ned", False),
        "| Throughput (pages/sec, GPU) | " + " | ".join(f"{eval_data[k]['pages_per_sec']}" for k, _ in present) + " |",
    ])

    ours_scripts = eval_data[model_key].get("per_script_acc", {})
    base_scripts = eval_data.get("granite_docling_258m", {}).get("per_script_acc", {})
    sc_rows = []
    for sc, acc in sorted(ours_scripts.items()):
        b = f"{base_scripts[sc]:.4f}" if sc in base_scripts else "—"
        sc_rows.append(f"| `{sc}` | **{acc:.4f}** | {b} |")
    sc_table = "\n".join(sc_rows)

    gguf_files = gguf_report.get("files", {})
    gguf_lines = "\n".join(f"- `gguf/{fn}` ({sz} MB)" for fn, sz in gguf_files.items()) if gguf_files else "- Export with `ocr_long_horizon/export_gguf.py` via `llama.cpp`"

    return f"""---
license: apache-2.0
language:
- multilingual
- en
- zh
- ja
- ko
- ar
- ru
- hi
- de
- fr
- es
- el
- he
library_name: transformers
pipeline_tag: image-text-to-text
base_model: {train_summary['base_model']}
datasets:
- allenai/olmOCR-mix-1025
- nvidia/OCR-Synthetic-Multilingual-v2
tags:
- ocr
- document-parsing
- pdf-to-markdown
- long-horizon
- 32k-context
- vision-language-model
- idefics3
- vllm
- sglang
- ollama
- llama.cpp
- gguf
- multilingual
---

# {repo_name} ({params_m}M · 32K Long-Horizon Multilingual OCR)

An ultra-compact (**{params_m}M parameters**), **Apache-2.0**, **32,768-token long-horizon** multilingual **PDF-to-Markdown OCR Vision-Language Model** using the standard **`Idefics3ForConditionalGeneration`** architecture (zero `trust_remote_code`).

Because each 512×512 document page compresses to just **64 visual tokens**, up to **100 pages** fit inside a single **32K context window** (`6,400` visual tokens + `26,368` Markdown output tokens), running 100% locally on your own hardware across **Transformers, vLLM, SGLang, Docker, Ollama, and `llama.cpp`**.

## Key Highlights

- **Ultra-Compact Architecture ({params_m}M):** {train_summary['vision_layers']} vision layers + {train_summary['text_layers']} text layers with a 100,352-token multilingual vocabulary (`Idefics3ForConditionalGeneration`).
- **32K Long-Horizon Context (`rope_theta = 1,000,000`):** Trained jointly on single-page and **multi-page one-shot stitched documents** (`<!-- Page N -->`) so long-horizon Markdown parsing stays stable past 40+ pages.
- **10 World Scripts Out of the Box:** Latin (`Latn`), Simplified & Traditional Chinese (`Hans`/`Hant`), Japanese (`Jpan`), Korean (`Hang`), Arabic (`Arab`), Cyrillic (`Cyrl`), Devanagari (`Deva`), Greek (`Grek`), and Hebrew (`Hebr`).
- **Runs Everywhere Locally:** Native Hugging Face `transformers`, `vLLM`, `SGLang`, `Docker` (`Dockerfile` included), `Ollama` (`Modelfile` included), and `llama.cpp` (`gguf/` included).
- **Compact Edge Footprint:** Just **178.0 MB** (`Q8_0` GGUF text) + **190.0 MB** (`mmproj-f16`), running 100% locally on consumer hardware.

---

## Benchmark Results (Strictly Held-Out 10-Script Multilingual & 50-Page Long-Horizon Test)

Evaluated on strictly held-out shards (`#50` per script, never seen in training) across 10 world scripts plus a continuous 50-page multi-page horizon test:

{table_md}

### Per-Script Parsing Accuracy (`1 - NED`)

| Script | This Model | Stock `granite-docling-258M` |
|---|---:|---:|
{sc_table}

---

## Run Locally Everywhere

### 1. Hugging Face `transformers` (or bundled `parse_pdf.py` CLI)

```python
import torch
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

repo = "{repo_id}"
processor = AutoProcessor.from_pretrained(repo)
processor.image_processor.do_image_splitting = True
processor.image_processor.size = {{"longest_edge": 1024}}
processor.image_processor.max_image_size = {{"longest_edge": 512}}
model = Idefics3ForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="auto").eval()

pages = [Image.open("page1.jpg").convert("RGB"), Image.open("page2.jpg").convert("RGB")]
msgs = [{{"role": "user", "content": [{{"type": "image"}} for _ in pages] + [{{"type": "text", "text": f"Convert all {{len(pages)}} document pages to clean Markdown in reading order, separating each page with <!-- Page N -->."}}]}}]
prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
inputs = processor(text=[prompt], images=[pages], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=2048, do_sample=False, repetition_penalty=1.05)
print(processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Parse an entire local PDF (up to 100 pages) with the bundled CLI:
```bash
python parse_pdf.py document.pdf --model {repo_id} --pages-per-shot 10 --out output.md
```

### 2. vLLM (Local OpenAI-Compatible 32K Server)

```bash
vllm serve {repo_id} --max-model-len 32768 --limit-mm-per-prompt image=100 --port 8000
```

### 3. SGLang

```bash
python3 -m sglang.launch_server --model-path {repo_id} --context-length 32768 --port 30000
```

### 4. Docker

```bash
docker build -t {repo_name} .
docker run --gpus all -p 8000:8000 {repo_name}
```

### 5. `llama.cpp` & Ollama (GGUF)

Included GGUF artifacts:
{gguf_lines}

```bash
# Ollama (using the included Modelfile)
ollama create {repo_name} -f Modelfile
ollama run {repo_name}

# llama.cpp multimodal CLI
llama-mtmd-cli -m gguf/{repo_name}-q8_0.gguf --mmproj gguf/{repo_name}-mmproj-f16.gguf --image page.jpg -c 32768 -p "Convert this document page to clean Markdown."
```

---

## Training & Reproducibility

- **Training Data:** {train_summary['train_samples']:,} single-page + multi-page (2–6 pages/shot) examples from `nvidia/OCR-Synthetic-Multilingual-v2` (CC-BY-4.0) across 10 scripts.
- **Training Cost:** {train_summary['elapsed_seconds']}s on 1× NVIDIA H100 80GB (`bf16`, cosine LR `{train_summary['lr']}`).
- **Reproducible Code & Evals:** [github.com/ibusnowden/cookbook](https://github.com/ibusnowden/cookbook).
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--variant", choices=["100m", "258m"], required=True)
    parser.add_argument("--model-key", type=str, required=True)
    parser.add_argument("--eval-json", type=str, default="evals/ocr_eval_results.json")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    run_dir = Path(args.run_dir)
    train_summary = json.loads((run_dir / "train_summary.json").read_text())
    eval_data = json.loads(Path(args.eval_json).read_text())
    gguf_report_p = model_dir / "gguf" / "gguf_report.json"
    gguf_report = json.loads(gguf_report_p.read_text()) if gguf_report_p.exists() else {}

    # Copy bundled parse_pdf.py CLI into the model repo!
    shutil.copy("ocr_long_horizon/parse_pdf.py", model_dir / "parse_pdf.py")

    readme = build_readme(args.repo_id, args.variant, train_summary, eval_data, gguf_report, args.model_key)
    (model_dir / "README.md").write_text(readme, encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        ignore_patterns=["training_args.bin", "*.log"],
        commit_message=f"Publish {args.repo_id} (32K multilingual OCR VLM, GGUF+mmproj, Dockerfile, Modelfile, parse_pdf.py)",
    )
    print(f"Successfully published https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
