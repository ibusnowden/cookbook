"""
Comprehensive head-to-head evaluation for Multilingual PII & Clinical PHI Redaction.

Evaluates our mmBERT models alongside baseline `iiiorg/piiranha-v1-detect-personal-information`
on 5 strictly held-out benchmarks:
  1. nvidia/Nemotron-PII (test split, 2000 docs)
  2. gretelai/gretel-pii-masking-en-v1 (test split, 2000 docs)
  3. gretelai/synthetic_pii_finance_multilingual (test split, 2000 docs, per-language breakdown)
  4. nvidia/Nemotron-PII-Japan (held-out 2000 docs, Japanese)
  5. LukasKunhardt/multilingual-clinical-deid-benchmark (test split, 1980 clinical notes, 22 languages — ZERO-SHOT!)

Reports:
  - Entity-level strict & relaxed F1 (for our 22-class taxonomy)
  - Character-level binary PII Detection Precision, Recall, F1, and Specificity
    (apples-to-apples metric across different taxonomies, e.g. Piiranha 17-class vs our 22-class vs Clinical 7-class!)
  - Per-entity F1 breakdown & per-language breakdown
  - Inference latency (docs/sec, ms/doc)
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

from build_dataset import (
    LANG_NORMALIZE,
    align_gretel_en_entities,
    clean_and_merge_spans,
    parse_list_field,
)

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def predict_spans_sliding(
    model,
    tokenizer,
    texts,
    max_length=1024,
    stride=128,
    batch_size=32,
    device="cuda",
    exclude_labels=None,
):
    """Run token classification with sliding-window chunking for arbitrarily long texts."""
    exclude_labels = set(exclude_labels or [])
    id2label = model.config.id2label
    all_pred_spans = []

    # Process in batches; handle long docs cleanly with return_overflowing_tokens
    t0 = time.time()
    for b_start in range(0, len(texts), batch_size):
        batch_texts = texts[b_start : b_start + batch_size]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        sample_map = enc.pop("overflow_to_sample_mapping").tolist()
        offsets = enc.pop("offset_mapping").tolist()
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds = logits.argmax(dim=-1).cpu().tolist()

        # Reconstruct character-level predicted labels per document in batch
        doc_char_preds = [defaultdict(list) for _ in batch_texts]
        for chunk_i, doc_idx in enumerate(sample_map):
            doc_len = len(batch_texts[doc_idx])
            for pred_id, (cs, ce) in zip(preds[chunk_i], offsets[chunk_i]):
                if cs == ce or cs >= doc_len:
                    continue
                ce = min(ce, doc_len)
                lbl = id2label[int(pred_id)]
                if lbl == "O":
                    continue
                ent_type = lbl[2:] if (lbl.startswith("B-") or lbl.startswith("I-")) else lbl
                if ent_type in exclude_labels:
                    continue
                doc_char_preds[doc_idx][(cs, ce)].append((lbl, ent_type))

        for doc_idx, char_map in enumerate(doc_char_preds):
            # Convert token predictions into merged non-overlapping spans
            items = sorted(char_map.items(), key=lambda x: x[0][0])
            spans = []
            for (cs, ce), lbls in items:
                lbl, ent_type = lbls[0]
                is_b = lbl.startswith("B-")
                if (
                    spans
                    and spans[-1]["label"] == ent_type
                    and not is_b
                    and cs <= spans[-1]["end"] + 1
                ):
                    spans[-1]["end"] = max(spans[-1]["end"], ce)
                elif spans and spans[-1]["label"] == ent_type and cs <= spans[-1]["end"]:
                    spans[-1]["end"] = max(spans[-1]["end"], ce)
                else:
                    spans.append({"start": cs, "end": ce, "label": ent_type})
            all_pred_spans.append(spans)

    elapsed = time.time() - t0
    return all_pred_spans, elapsed


def char_binary_metrics(texts, gold_spans_list, pred_spans_list, core_only=False):
    """
    Exact character-level binary PII detection metrics (apples-to-apples across any label taxonomy).
    Also computes span-level overlap recall (at least 50% char overlap with any predicted PII span).
    """
    tp = fp = fn = tn = 0
    span_total = 0
    span_hit = 0
    pred_span_total = 0
    pred_span_hit = 0

    for text, g_spans, p_spans in zip(texts, gold_spans_list, pred_spans_list):
        n = len(text)
        if n == 0:
            continue
        g_mask = np.zeros(n, dtype=np.bool_)
        p_mask = np.zeros(n, dtype=np.bool_)
        for s in g_spans:
            g_mask[max(0, s["start"]) : min(n, s["end"])] = True
        for s in p_spans:
            p_mask[max(0, s["start"]) : min(n, s["end"])] = True

        # Ignore pure whitespace characters for fair token/char accounting
        non_ws = np.fromiter((not c.isspace() for c in text), dtype=np.bool_, count=n)
        g_m = g_mask & non_ws
        p_m = p_mask & non_ws

        tp += int(np.sum(g_m & p_m))
        fp += int(np.sum((~g_m) & p_m))
        fn += int(np.sum(g_m & (~p_m)))
        tn += int(np.sum((~g_m) & (~p_m)))

        for s in g_spans:
            span_total += 1
            seg = p_mask[max(0, s["start"]) : min(n, s["end"])]
            if len(seg) > 0 and seg.mean() >= 0.5:
                span_hit += 1
        for s in p_spans:
            pred_span_total += 1
            seg = g_mask[max(0, s["start"]) : min(n, s["end"])]
            if len(seg) > 0 and seg.mean() >= 0.5:
                pred_span_hit += 1

    char_p = tp / max(1, tp + fp)
    char_r = tp / max(1, tp + fn)
    char_f1 = 2 * char_p * char_r / max(1e-9, char_p + char_r)
    spec = tn / max(1, tn + fp)

    sp_r = span_hit / max(1, span_total)
    sp_p = pred_span_hit / max(1, pred_span_total)
    sp_f1 = 2 * sp_p * sp_r / max(1e-9, sp_p + sp_r)

    return {
        "char_precision": round(char_p, 4),
        "char_recall": round(char_r, 4),
        "char_f1": round(char_f1, 4),
        "specificity": round(spec, 4),
        "span_binary_precision": round(sp_p, 4),
        "span_binary_recall": round(sp_r, 4),
        "span_binary_f1": round(sp_f1, 4),
    }


def typed_span_metrics(gold_spans_list, pred_spans_list):
    """Exact & relaxed (>=50% overlap, same label) typed entity F1 + per-class breakdown."""
    tp_c = Counter()
    fp_c = Counter()
    fn_c = Counter()
    exact_tp = exact_fp = exact_fn = 0

    for g_spans, p_spans in zip(gold_spans_list, pred_spans_list):
        g_set = {(s["start"], s["end"], s["label"]) for s in g_spans}
        p_set = {(s["start"], s["end"], s["label"]) for s in p_spans}
        exact_tp += len(g_set & p_set)
        exact_fp += len(p_set - g_set)
        exact_fn += len(g_set - p_set)

        matched_g = set()
        for ps in p_spans:
            found = False
            for gi, gs in enumerate(g_spans):
                if gi in matched_g or gs["label"] != ps["label"]:
                    continue
                inter = min(gs["end"], ps["end"]) - max(gs["start"], ps["start"])
                union = max(gs["end"], ps["end"]) - min(gs["start"], ps["start"])
                if inter > 0 and inter / max(1, union) >= 0.5:
                    matched_g.add(gi)
                    tp_c[ps["label"]] += 1
                    found = True
                    break
            if not found:
                fp_c[ps["label"]] += 1
        for gi, gs in enumerate(g_spans):
            if gi not in matched_g:
                fn_c[gs["label"]] += 1

    tot_tp = sum(tp_c.values())
    tot_fp = sum(fp_c.values())
    tot_fn = sum(fn_c.values())
    rel_p = tot_tp / max(1, tot_tp + tot_fp)
    rel_r = tot_tp / max(1, tot_tp + tot_fn)
    rel_f1 = 2 * rel_p * rel_r / max(1e-9, rel_p + rel_r)

    ex_p = exact_tp / max(1, exact_tp + exact_fp)
    ex_r = exact_tp / max(1, exact_tp + exact_fn)
    ex_f1 = 2 * ex_p * ex_r / max(1e-9, ex_p + ex_r)

    per_class = {}
    for lbl in sorted(set(tp_c.keys()) | set(fp_c.keys()) | set(fn_c.keys())):
        t, f_p, f_n = tp_c[lbl], fp_c[lbl], fn_c[lbl]
        p = t / max(1, t + f_p)
        r = t / max(1, t + f_n)
        f1 = 2 * p * r / max(1e-9, p + r)
        per_class[lbl] = {"p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4), "support": t + f_n}

    return {
        "typed_exact_f1": round(ex_f1, 4),
        "typed_relaxed_precision": round(rel_p, 4),
        "typed_relaxed_recall": round(rel_r, 4),
        "typed_relaxed_f1": round(rel_f1, 4),
        "per_class": per_class,
    }


def load_benchmarks(data_dir: Path, max_per_set: int = 1500):
    benchmarks = {}

    # 1. Nemotron-PII held-out test
    ds = load_dataset("nvidia/Nemotron-PII", split="test").shuffle(seed=123).select(range(max_per_set))
    benchmarks["nemotron_pii_en_test"] = {
        "texts": [r["text"] for r in ds],
        "spans": [clean_and_merge_spans(r["text"], parse_list_field(r["spans"])) for r in ds],
        "langs": ["en"] * len(ds),
        "same_taxonomy": True,
    }

    # 2. Gretel EN held-out test
    ds = load_dataset("gretelai/gretel-pii-masking-en-v1", split="test").shuffle(seed=123).select(range(max_per_set))
    benchmarks["gretel_pii_en_test"] = {
        "texts": [r["text"] for r in ds],
        "spans": [align_gretel_en_entities(r["text"], parse_list_field(r["entities"])) for r in ds],
        "langs": ["en"] * len(ds),
        "same_taxonomy": True,
    }

    # 3. Gretel Multilingual Finance held-out test
    ds = load_dataset("gretelai/synthetic_pii_finance_multilingual", split="test").shuffle(seed=123).select(range(max_per_set))
    benchmarks["gretel_finance_multi_test"] = {
        "texts": [r["generated_text"] for r in ds],
        "spans": [clean_and_merge_spans(r["generated_text"], parse_list_field(r["pii_spans"])) for r in ds],
        "langs": [LANG_NORMALIZE.get(str(r.get("language", "English")), "en") for r in ds],
        "same_taxonomy": True,
    }

    # 4. Nemotron-PII-Japan held-out test (saved during build_dataset)
    jp_path = data_dir / "nemotron_jp_heldout_test.jsonl"
    if jp_path.exists():
        rows = [json.loads(line) for line in jp_path.read_text().splitlines()][:max_per_set]
        benchmarks["nemotron_pii_ja_test"] = {
            "texts": [r["text"] for r in rows],
            "spans": [json.loads(r["spans_json"]) for r in rows],
            "langs": ["ja"] * len(rows),
            "same_taxonomy": True,
        }

    # 5. Multilingual Clinical De-ID (22 European languages, ZERO-SHOT!)
    ds = load_dataset("LukasKunhardt/multilingual-clinical-deid-benchmark", split="test")
    clin_spans = []
    for r in ds:
        sps = []
        for s in r["spans"]:
            sps.append({"start": int(s["start"]), "end": int(s["end"]), "label": s["label"]})
        clin_spans.append(sps)
    benchmarks["clinical_deid_22lang_zeroshot"] = {
        "texts": [r["text"] for r in ds],
        "spans": clin_spans,
        "langs": [r["language"] for r in ds],
        "same_taxonomy": False,
    }
    return benchmarks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="List of name=path_or_repo specs")
    parser.add_argument("--data-dir", type=str, default="data/processed/pii_unified")
    parser.add_argument("--out", type=str, default="evals/pii_eval_results.json")
    parser.add_argument("--max-per-set", type=int, default=1500)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    benchmarks = load_benchmarks(Path(args.data_dir), max_per_set=args.max_per_set)
    results = {}

    for spec in args.models:
        name, model_path = spec.split("=", 1)
        print("=" * 80, flush=True)
        print(f"Evaluating: {name} ({model_path})", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForTokenClassification.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        ).to(device).eval()

        n_params = sum(p.numel() for p in model.parameters())
        # Respect model's true max position embeddings (e.g. 256 for piiranha, 1024/2048 for mmBERT)
        max_pos = getattr(model.config, "max_position_embeddings", 512)
        if "piiranha" in model_path.lower():
            eval_max_len = 256
            stride = 32
        else:
            eval_max_len = min(2048, max_pos)
            stride = 128

        model_res = {
            "model_path": model_path,
            "num_parameters": n_params,
            "eval_max_length": eval_max_len,
            "benchmarks": {},
        }

        for b_name, b_data in benchmarks.items():
            texts = b_data["texts"]
            g_spans = b_data["spans"]
            langs = b_data["langs"]
            preds, elapsed = predict_spans_sliding(
                model, tokenizer, texts,
                max_length=eval_max_len, stride=stride,
                batch_size=32, device=device,
            )
            bin_m = char_binary_metrics(texts, g_spans, preds)
            entry = {
                "n_docs": len(texts),
                "docs_per_sec": round(len(texts) / max(elapsed, 1e-6), 1),
                "binary": bin_m,
            }
            if b_data["same_taxonomy"] and "piiranha" not in model_path.lower():
                entry["typed"] = typed_span_metrics(g_spans, preds)

            # Per-language breakdown if multilingual
            uniq_langs = sorted(set(langs))
            if len(uniq_langs) > 1:
                per_lang = {}
                for lg in uniq_langs:
                    idxs = [i for i, x in enumerate(langs) if x == lg]
                    if len(idxs) < 15:
                        continue
                    lm = char_binary_metrics(
                        [texts[i] for i in idxs],
                        [g_spans[i] for i in idxs],
                        [preds[i] for i in idxs],
                    )
                    per_lang[lg] = {"n": len(idxs), "char_f1": lm["char_f1"], "span_binary_f1": lm["span_binary_f1"], "char_recall": lm["char_recall"]}
                entry["per_language"] = per_lang

            model_res["benchmarks"][b_name] = entry
            typed_str = f" | typed_rel_F1={entry['typed']['typed_relaxed_f1']:.4f}" if "typed" in entry else ""
            print(
                f"  [{b_name:30s}] char_F1={bin_m['char_f1']:.4f} (P={bin_m['char_precision']:.4f} R={bin_m['char_recall']:.4f}) "
                f"span_F1={bin_m['span_binary_f1']:.4f}{typed_str} | {entry['docs_per_sec']} docs/s",
                flush=True,
            )

        # Macro average char F1 and span binary F1 across all 5 benchmarks
        b_vals = list(model_res["benchmarks"].values())
        model_res["macro_char_f1"] = round(float(np.mean([v["binary"]["char_f1"] for v in b_vals])), 4)
        model_res["macro_span_binary_f1"] = round(float(np.mean([v["binary"]["span_binary_f1"] for v in b_vals])), 4)
        print(f"  ==> MACRO AVG (5 benchmarks): char_F1={model_res['macro_char_f1']:.4f} | span_F1={model_res['macro_span_binary_f1']:.4f}", flush=True)
        results[name] = model_res

        del model
        torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved evaluation results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
