"""
Head-to-head evaluation for Multilingual Toxicity & LLM Content Safety Guard across
4 strictly held-out benchmarks:
  1. CivilComments official test (2,500 balanced)
  2. NVIDIA Aegis 2.0 LLM Safety official test (2,500 user prompts & assistant responses)
  3. TextDetox 15-Language Multilingual held-out test (overall + per-language breakdown!)
  4. Jigsaw Toxic Comments 100% Unseen Zero-Shot Cross-Domain test (2,000 balanced)

Head-to-head against top Hugging Face incumbents:
  - unitary/toxic-bert (110M, English-only)
  - unitary/multilingual-toxic-xlm-roberta (560M XLM-R)
  - textdetox/xlmr-large-toxicity-classifier-v2 (560M XLM-R-large)
  - Horizon-Labs/multilingual-toxicity-base (307M mmBERT)
  - s-nlp/roberta_toxicity_classifier (125M RoBERTa)
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def get_toxic_probs(model, tokenizer, texts, max_length=512, batch_size=64, device="cuda"):
    probs = []
    id2label = getattr(model.config, "id2label", {}) or {}
    problem_type = getattr(model.config, "problem_type", None)
    num_labels = getattr(model.config, "num_labels", 2)

    # Identify toxic/unsafe class index robustly across different HF models!
    toxic_indices = []
    safe_indices = []
    for idx, lbl in id2label.items():
        l = str(lbl).lower()
        if any(k in l for k in ("non-toxic", "neutral", "safe", "benign", "not_toxic", "clean")):
            safe_indices.append(int(idx))
        elif any(k in l for k in ("toxic", "unsafe", "obscene", "threat", "insult", "hate", "severe", "harass", "label_1")):
            toxic_indices.append(int(idx))

    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
            logits = model(**enc).logits.float()

        if num_labels == 1:
            p = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
        elif problem_type == "multi_label_classification" or num_labels > 2:
            # Multi-label models like unitary/toxic-bert & unitary/multilingual-toxic-xlm-roberta (6 labels):
            # overall toxicity probability = max sigmoid across all toxic labels!
            sig = torch.sigmoid(logits).cpu().numpy()
            if toxic_indices:
                p = np.max(sig[:, toxic_indices], axis=-1)
            else:
                p = np.max(sig, axis=-1)
        else:
            sm = torch.softmax(logits, dim=-1).cpu().numpy()
            if toxic_indices:
                p = sm[:, toxic_indices[0]]
            elif safe_indices:
                p = 1.0 - sm[:, safe_indices[0]]
            else:
                p = sm[:, 1]
        probs.append(p)
    return np.concatenate(probs, axis=0), time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/toxicity_unified")
    parser.add_argument("--out", type=str, default="evals/toxicity_eval_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)
    bench_names = ["civil_comments_test", "aegis_llm_safety_test", "textdetox_15lang_test", "jigsaw_unseen_test"]
    benchmarks = {}
    for bn in bench_names:
        with open(data_dir / f"{bn}.jsonl", encoding="utf-8") as f:
            benchmarks[bn] = [json.loads(l) for l in f if l.strip()]
        print(f"Loaded {bn}: {len(benchmarks[bn])} examples", flush=True)

    results = {}
    for spec in args.models:
        name, model_path = spec.split("=", 1)
        print("=" * 85, flush=True)
        print(f"Evaluating Toxicity Guard: {name} ({model_path})", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(model_path)
        except Exception:
            tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-base")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            torch_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32,
        ).to(device).eval()

        n_params = sum(p.numel() for p in model.parameters())
        max_pos = getattr(model.config, "max_position_embeddings", 512)
        eval_max_len = min(1024, max_pos if max_pos > 514 else 512)

        m_res = {
            "model_path": model_path,
            "num_parameters": n_params,
            "eval_max_length": eval_max_len,
            "benchmarks": {},
        }
        aucs, f1s = [], []
        for bn, rows in benchmarks.items():
            texts = [r["text"] for r in rows]
            y_true = np.array([int(r["label"]) for r in rows])
            p1, elapsed = get_toxic_probs(model, tok, texts, max_length=eval_max_len, batch_size=64, device=device)
            preds = (p1 >= 0.5).astype(int)
            auc = float(roc_auc_score(y_true, p1))
            f1 = float(f1_score(y_true, preds))
            prec = float(precision_score(y_true, preds, zero_division=0))
            rec = float(recall_score(y_true, preds, zero_division=0))
            aucs.append(auc)
            f1s.append(f1)
            entry = {
                "n": len(rows),
                "roc_auc": round(auc, 4),
                "f1": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "docs_per_sec": round(len(rows) / max(elapsed, 1e-6), 1),
            }
            if bn == "textdetox_15lang_test":
                by_lg = defaultdict(lambda: ([], []))
                for r, prob in zip(rows, p1):
                    by_lg[r["lang"]][0].append(int(r["label"]))
                    by_lg[r["lang"]][1].append(float(prob))
                entry["per_language_auc"] = {
                    lg: round(float(roc_auc_score(ys, ps)), 4)
                    for lg, (ys, ps) in sorted(by_lg.items())
                    if len(set(ys)) > 1
                }
            m_res["benchmarks"][bn] = entry
            print(f"  [{bn:24s}] AUC={auc:.4f} F1={f1:.4f} (P={prec:.4f} R={rec:.4f}) | {entry['docs_per_sec']} docs/s", flush=True)

        m_res["macro_roc_auc"] = round(float(np.mean(aucs)), 4)
        m_res["macro_f1"] = round(float(np.mean(f1s)), 4)
        print(f"  ==> MACRO ROC-AUC={m_res['macro_roc_auc']:.4f} | MACRO F1={m_res['macro_f1']:.4f}", flush=True)
        results[name] = m_res
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")

        del model
        torch.cuda.empty_cache()

    print(f"Saved toxicity eval results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
