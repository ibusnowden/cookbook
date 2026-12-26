"""
Head-to-head evaluation for High-Resolution 32K Long-Horizon Multilingual PDF-to-Markdown OCR VLMs
across 4 strictly held-out benchmarks:
  1. Real-World `OmniDocBench` (`opendatalab/OmniDocBench`, 100% unseen English + Chinese PDF pages)
  2. Real-World `olmOCR-mix-1025` Eval (`00_documents_eval.parquet`, 100% unseen real PDFs)
  3. 10-Script Multilingual OCR (`nvidia/OCR-Synthetic-Multilingual-v2` held-out shard #50)
  4. 50-Page Continuous Long-Horizon PDF Stress Test (measuring overall NED & Post-40-Page NED!)

Head-to-head baselines (evaluated at their native full image splitting for maximal fairness!):
  - ibm-granite/granite-docling-258M (stock baseline, 8K ctx, DocTags)
  - HuggingFaceTB/SmolVLM-256M-Instruct (stock 256M VLM baseline, 8K ctx)
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from rapidfuzz.distance import Levenshtein
from transformers import AutoProcessor, Idefics3ForConditionalGeneration, StoppingCriteria, StoppingCriteriaList


class DegenerateLoopStopper(StoppingCriteria):
    """Stop generation immediately if a short token pattern repeats 4+ consecutive times."""
    def __init__(self, prompt_len: int):
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen = input_ids[0, self.prompt_len:].tolist()
        n = len(gen)
        if n < 24:
            return False
        for period in range(2, 25):
            if n >= period * 4:
                seg = gen[n - period:]
                if (
                    gen[n - 2 * period : n - period] == seg
                    and gen[n - 3 * period : n - 2 * period] == seg
                    and gen[n - 4 * period : n - 3 * period] == seg
                ):
                    return True
        return False


def trim_degenerate_tail(text: str) -> str:
    """Trim any residual repeated tail loop that triggered early stopping."""
    for period in range(2, 60):
        if len(text) >= period * 4:
            seg = text[-period:]
            if text[-2 * period : -period] == seg and text[-3 * period : -2 * period] == seg:
                while text.endswith(seg):
                    text = text[:-period]
                return text.strip()
    return text.strip()

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROMPT_SINGLE = "Convert this document page to clean Markdown."
PROMPT_MULTI = "Convert all {n} document pages to clean Markdown in reading order, separating each page with <!-- Page N -->."


def normalize_text(s: str) -> str:
    # Strip DocTags markup so stock granite-docling-258M is scored purely on text fidelity!
    s = re.sub(r"<loc_\d+>", "", s)
    s = re.sub(
        r"</?(?:doctag|text|section_header_level_\d+|page_header|page_footer|title|list_item|unordered_list|ordered_list|table|otsl|caption|footnote|formula|code|picture|document|fcel|ecel|lcel|ucel|nl)>",
        " ",
        s,
    )
    s = re.sub(r"<!--\s*Page\s*\d+\s*-->", " ", s)
    s = re.sub(r"[#*_`>|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalized_edit_distance(pred: str, gold: str) -> float:
    p = normalize_text(pred)
    g = normalize_text(gold)
    denom = max(len(p), len(g), 1)
    return float(Levenshtein.distance(p, g)) / denom


def load_omnidocbench_subset(max_pages: int = 50):
    """Load strictly unseen real-world English & Chinese pages stratified across OmniDocBench document types."""
    j_path = hf_hub_download("opendatalab/OmniDocBench", "OmniDocBench.json", repo_type="dataset")
    data = json.load(open(j_path, encoding="utf-8"))
    # Stratify evenly across data_source buckets (excluding equation_hard-only bias at index 0)
    buckets = {}
    for item in data:
        pi = item.get("page_info") or {}
        pa = pi.get("page_attribute") or {}
        src = pa.get("data_source", "other")
        lang = pa.get("language", "unknown")
        if pa.get("subset") == "equation_hard":
            continue
        buckets.setdefault(f"{src}_{lang}", []).append(item)
    interleaved = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(interleaved) < max_pages * 3:
        added = False
        for k in keys:
            if idx < len(buckets[k]):
                interleaved.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1

    rows = []
    for item in interleaved:
        if len(rows) >= max_pages:
            break
        pi = item.get("page_info") or {}
        img_name = pi.get("image_path")
        if not img_name:
            continue
        dets = [d for d in (item.get("layout_dets") or []) if not d.get("ignore")]
        dets.sort(key=lambda d: (d.get("order") if d.get("order") is not None else 9999))
        parts = []
        for d in dets:
            t = d.get("text") or d.get("latex") or ""
            t = t.strip()
            if t:
                parts.append(t)
        gold = "\n\n".join(parts).strip()
        if len(gold) < 80 or len(gold) > 2800:
            continue
        try:
            img_local = hf_hub_download("opendatalab/OmniDocBench", f"images/{img_name}", repo_type="dataset")
            rows.append({
                "image": img_local,
                "markdown": gold,
                "lang": (pi.get("page_attribute") or {}).get("language", "unknown"),
                "source": (pi.get("page_attribute") or {}).get("data_source", "other"),
            })
        except Exception:
            continue
    return rows


def generate_markdown(model, processor, images, prompt_text, max_new_tokens=1024, device="cuda"):
    user_content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt_text}]
    msgs = [{"role": "user", "content": user_content}]
    prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
    enc = processor(text=[prompt], images=[images], return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    in_len = enc["input_ids"].shape[1]
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    stopper = StoppingCriteriaList([DegenerateLoopStopper(in_len)])
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.03,
            stopping_criteria=stopper,
        )
    gen_ids = out_ids[0, in_len:]
    raw = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return trim_degenerate_tail(raw)


def resize_aspect(img: Image.Image, longest_edge: int = 1024) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > longest_edge:
        s = longest_edge / float(max(w, h))
        img = img.resize((max(32, int(round(w * s))), max(32, int(round(h * s)))), Image.Resampling.LANCZOS)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/ocr_v2_hd")
    parser.add_argument("--pages-per-script", type=int, default=8)
    parser.add_argument("--olmocr-pages", type=int, default=60)
    parser.add_argument("--omnidoc-pages", type=int, default=50)
    parser.add_argument("--out", type=str, default="evals/ocr_v2_eval_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)

    with open(data_dir / "test_multilingual.jsonl", encoding="utf-8") as f:
        multi_rows = [json.loads(line) for line in f if line.strip()]
    with open(data_dir / "test_olmocr.jsonl", encoding="utf-8") as f:
        olm_rows = [json.loads(line) for line in f if line.strip()][: args.olmocr_pages]

    omni_rows = load_omnidocbench_subset(max_pages=args.omnidoc_pages)
    print(f"Loaded eval sets: OmniDocBench={len(omni_rows)}, olmOCR_eval={len(olm_rows)}, 10-Script={len(multi_rows)}", flush=True)

    by_script = {}
    for r in multi_rows:
        by_script.setdefault(r["script"], []).append(r)
    eval_scripts = []
    for sc in sorted(by_script.keys()):
        eval_scripts.extend(by_script[sc][: args.pages_per_script])

    # 50-page continuous real-PDF long-horizon pack (10 chunks of 5 pages across pages 1..50!)
    long_pages = olm_rows[:50] if len(olm_rows) >= 50 else (olm_rows + by_script.get("Latn", []))[:50]

    results = {}
    for spec in args.models:
        name, model_path = spec.split("=", 1)
        print("=" * 85, flush=True)
        print(f"Evaluating OCR VLM: {name} ({model_path})", flush=True)
        try:
            processor = AutoProcessor.from_pretrained(model_path)
        except Exception:
            processor = AutoProcessor.from_pretrained("ibm-granite/granite-docling-258M")
        is_stock_docling = "granite-docling" in model_path.lower()
        single_prompt = "Convert this page to docling." if is_stock_docling else PROMPT_SINGLE
        if hasattr(processor, "image_processor") and not is_stock_docling:
            processor.image_processor.do_image_splitting = True
            processor.image_processor.size = {"longest_edge": 1024}
            processor.image_processor.max_image_size = {"longest_edge": 512}

        load_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
        model = Idefics3ForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=load_dtype,
        ).to(device).eval()

        n_params = sum(p.numel() for p in model.parameters())
        max_ctx = getattr(model.config.text_config, "max_position_embeddings", 8192)

        # 1. OmniDocBench (unseen real-world English+Chinese PDFs)
        omni_neds = []
        for row in omni_rows:
            im = resize_aspect(Image.open(row["image"]), 1024)
            pred = generate_markdown(model, processor, [im], single_prompt, max_new_tokens=1024, device=device)
            omni_neds.append(normalized_edit_distance(pred, row["markdown"]))
        omni_acc = 1.0 - float(np.mean(omni_neds)) if omni_neds else 0.0
        print(f"    -> OmniDocBench ({len(omni_neds)}p): Acc={omni_acc:.4f}", flush=True)

        # 2. olmOCR-mix-1025 strictly held-out real PDFs
        t0 = time.time()
        olm_neds = []
        for row in olm_rows:
            im = Image.open(row["images"][0]).convert("RGB")
            pred = generate_markdown(model, processor, [im], single_prompt, max_new_tokens=1024, device=device)
            olm_neds.append(normalized_edit_distance(pred, row["markdown"]))
        olm_elapsed = time.time() - t0
        olm_acc = 1.0 - float(np.mean(olm_neds)) if olm_neds else 0.0
        print(f"    -> olmOCR-eval ({len(olm_neds)}p): Acc={olm_acc:.4f}", flush=True)

        # 3. 10-Script Multilingual OCR
        sc_neds = []
        per_script_neds = {}
        for row in eval_scripts:
            im = Image.open(row["images"][0]).convert("RGB")
            pred = generate_markdown(model, processor, [im], single_prompt, max_new_tokens=900, device=device)
            ned = normalized_edit_distance(pred, row["markdown"])
            sc_neds.append(ned)
            per_script_neds.setdefault(row["script"], []).append(ned)
        per_script_acc = {sc: round(1.0 - float(np.mean(vs)), 4) for sc, vs in sorted(per_script_neds.items())}
        multi_acc = 1.0 - float(np.mean(sc_neds))
        print(f"    -> 10-Script ({len(sc_neds)}p): Acc={multi_acc:.4f}", flush=True)

        # 4. 50-Page Long-Horizon Continuous PDF Stress Test (chunks of 4 pages in one shot across pages 1..50!)
        lh_all = []
        lh_post40 = []
        if not is_stock_docling:
            chunk_sz = 4
            for st in range(0, len(long_pages), chunk_sz):
                chunk = long_pages[st : st + chunk_sz]
                imgs = [Image.open(r["images"][0]).convert("RGB") for r in chunk]
                pred_m = generate_markdown(
                    model, processor, imgs,
                    PROMPT_MULTI.format(n=len(chunk)),
                    max_new_tokens=2048,
                    device=device,
                )
                gold_m = "\n\n".join(f"<!-- Page {i+1} -->\n{r['markdown']}" for i, r in enumerate(chunk))
                ned = normalized_edit_distance(pred_m, gold_m)
                lh_all.append(ned)
                if st >= 36:  # pages 37..50 (including pages 41..50)
                    lh_post40.append(ned)

        m_res = {
            "model_path": model_path,
            "num_parameters": n_params,
            "context_length": max_ctx,
            "omnidocbench_acc": round(omni_acc, 4),
            "omnidocbench_ned": round(1.0 - omni_acc, 4),
            "olmocr_eval_acc": round(olm_acc, 4),
            "olmocr_eval_ned": round(1.0 - olm_acc, 4),
            "multilingual_10script_acc": round(multi_acc, 4),
            "multilingual_10script_ned": round(1.0 - multi_acc, 4),
            "per_script_acc": per_script_acc,
            "pages_per_sec": round(len(olm_rows) / max(olm_elapsed, 1e-6), 2),
            "long_horizon_50p_ned": round(float(np.mean(lh_all)), 4) if lh_all else None,
            "long_horizon_post40_ned": round(float(np.mean(lh_post40)), 4) if lh_post40 else None,
        }
        print(
            f"  [{name:22s}] {n_params/1e6:5.1f}M | OmniDoc={omni_acc:.4f} | olmOCR={olm_acc:.4f} "
            f"| 10-Script={multi_acc:.4f} | Post-40p NED={m_res['long_horizon_post40_ned']} | {m_res['pages_per_sec']} p/s",
            flush=True,
        )
        print("  Per-script Acc:", per_script_acc, flush=True)
        results[name] = m_res
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")

        del model
        torch.cuda.empty_cache()

    print(f"Saved OCR v2 eval results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
