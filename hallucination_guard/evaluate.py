"""
Head-to-head evaluation for Multilingual RAG Hallucination & Faithfulness Guard.

Evaluates our mmBERT models alongside incumbents:
  - vectara/hallucination_evaluation_model (HHEM-2.1-Open, 77k dl/mo)
  - Horizon-Labs/hallucination-guard-base

Across strictly held-out benchmarks:
  1. wandb/RAGTruth-processed test (2,700 — overall + per-task Summary, QA, Data2txt)
  2. pminervini/HaluEval held-out test (3,000 — QA, Dialogue, Summarization)
  3. facebook/xnli test (15 languages — ar, bg, de, el, en, es, fr, hi, ru, sw, th, tr, ur, vi, zh!)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def score_pairs(model, tokenizer, pairs, model_path, max_length=1536, batch_size=32, device="cuda"):
    """Return P(FAITHFUL / CONSISTENT) in [0, 1] for each (context, claim) pair."""
    t0 = time.time()
    if hasattr(model, "predict") and "vectara" in model_path.lower():
        # Vectara HHEM custom predict() API returns faithfulness probability
        scores = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            with torch.no_grad():
                out = model.predict(batch)
            if torch.is_tensor(out):
                out = out.float().cpu().numpy()
            scores.append(np.asarray(out, dtype=np.float32).reshape(-1))
        return np.concatenate(scores, axis=0), time.time() - t0

    # Standard sequence classification model (check negative prefixes before positive substrings!)
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    faithful_idx = 1
    for idx, name in id2label.items():
        if any(neg in name for neg in ("unsupport", "unfaith", "halluc", "contradict", "inconsistent")):
            continue
        if any(tok in name for tok in ("faithful", "consistent", "entail", "grounded", "supported", "factual")):
            faithful_idx = idx
            break

    probs = []
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        ctxs = [p[0] for p in batch]
        claims = [p[1] for p in batch]
        enc = tokenizer(
            ctxs,
            claims,
            truncation="only_first",
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(**enc).logits.float()
        p = torch.softmax(logits, dim=-1)[:, faithful_idx].cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0), time.time() - t0


def load_benchmarks(data_dir: Path):
    suite = {}

    # 1. RAGTruth test (2,700)
    rt = load_dataset("wandb/RAGTruth-processed", split="test")
    pairs, labels, tasks = [], [], []
    for r in rt:
        hlp = r.get("hallucination_labels_processed") or {}
        is_hall = (hlp.get("evident_conflict", 0) > 0) or (hlp.get("baseless_info", 0) > 0)
        ctx = r["context"] or ""
        if r.get("query"):
            ctx = f"Question/Task: {r['query']}\n\nContext:\n{ctx}"
        pairs.append((ctx, r["output"] or ""))
        labels.append(0 if is_hall else 1)
        tasks.append(str(r.get("task_type") or "other"))
    suite["ragtruth_test"] = {"pairs": pairs, "labels": labels, "subgroups": tasks}

    # 2. HaluEval held-out test (3,000)
    he_path = data_dir / "halueval_heldout_test.jsonl"
    if he_path.exists():
        rows = [json.loads(line) for line in he_path.read_text().splitlines()]
        suite["halueval_test"] = {
            "pairs": [(r["context"], r["claim"]) for r in rows],
            "labels": [int(r["label"]) for r in rows],
            "subgroups": [r["source"] for r in rows],
        }

    # 3. XNLI 15-language held-out test (200 per language = 3,000 pairs)
    xnli_langs = ["ar", "bg", "de", "el", "en", "es", "fr", "hi", "ru", "sw", "th", "tr", "ur", "vi", "zh"]
    xnli_test = load_dataset("facebook/xnli", "all_languages", split="test").shuffle(seed=123).select(range(200))
    x_pairs, x_labels, x_langs = [], [], []
    for r in xnli_test:
        lbl = 1 if int(r["label"]) == 0 else 0
        hyp_map = dict(zip(r["hypothesis"]["language"], r["hypothesis"]["translation"]))
        for lg in xnli_langs:
            if lg in r["premise"] and lg in hyp_map:
                x_pairs.append((r["premise"][lg], hyp_map[lg]))
                x_labels.append(lbl)
                x_langs.append(lg)
    suite["xnli_15lang_test"] = {"pairs": x_pairs, "labels": x_labels, "subgroups": x_langs}
    return suite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/hallucination_unified")
    parser.add_argument("--out", type=str, default="evals/hallucination_eval_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    suite = load_benchmarks(Path(args.data_dir))
    results = {}

    for spec in args.models:
        name, model_path = spec.split("=", 1)
        print("=" * 85, flush=True)
        print(f"Evaluating: {name} ({model_path})", flush=True)
        is_vectara = "vectara" in model_path.lower()
        try:
            tokenizer = None if is_vectara else AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_path,
                trust_remote_code=is_vectara,
                torch_dtype=torch.float32 if is_vectara else (torch.bfloat16 if device == "cuda" else torch.float32),
            ).to(device).eval()
        except Exception as e:
            print(f"  SKIP {name} due to load error: {e}", flush=True)
            continue

        n_params = sum(p.numel() for p in model.parameters())
        max_pos = getattr(model.config, "max_position_embeddings", 512)
        eval_max_len = min(1536, max_pos) if max_pos > 512 else 512

        m_res = {
            "model_path": model_path,
            "num_parameters": n_params,
            "benchmarks": {},
        }
        aucs = []
        for b_name, b_data in suite.items():
            probs, elapsed = score_pairs(model, tokenizer, b_data["pairs"], model_path, max_length=eval_max_len, batch_size=32, device=device)
            labels = np.array(b_data["labels"], dtype=int)
            preds = (probs >= 0.5).astype(int)
            auc = float(roc_auc_score(labels, probs))
            acc = float(accuracy_score(labels, preds))
            hall_f1 = float(f1_score(1 - labels, 1 - preds, zero_division=0))
            faith_f1 = float(f1_score(labels, preds, zero_division=0))

            sub_metrics = {}
            subgroups = b_data.get("subgroups") or []
            for sg in sorted(set(subgroups)):
                idxs = [i for i, x in enumerate(subgroups) if x == sg]
                if len(idxs) < 20 or len(set(labels[idxs])) < 2:
                    continue
                sub_metrics[sg] = {
                    "n": len(idxs),
                    "roc_auc": round(float(roc_auc_score(labels[idxs], probs[idxs])), 4),
                    "accuracy": round(float(accuracy_score(labels[idxs], preds[idxs])), 4),
                }

            entry = {
                "n": len(labels),
                "roc_auc": round(auc, 4),
                "accuracy": round(acc, 4),
                "hallucination_f1": round(hall_f1, 4),
                "faithful_f1": round(faith_f1, 4),
                "docs_per_sec": round(len(labels) / max(elapsed, 1e-6), 1),
                "subgroups": sub_metrics,
            }
            m_res["benchmarks"][b_name] = entry
            aucs.append(auc)
            print(f"  [{b_name:20s}] ROC_AUC={auc:.4f} Acc={acc:.4f} Hall_F1={hall_f1:.4f} | {entry['docs_per_sec']} pairs/s", flush=True)

        m_res["macro_roc_auc"] = round(float(np.mean(aucs)), 4)
        print(f"  ==> MACRO ROC_AUC (3 benchmarks): {m_res['macro_roc_auc']:.4f}", flush=True)
        results[name] = m_res
        del model
        torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved hallucination eval results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
