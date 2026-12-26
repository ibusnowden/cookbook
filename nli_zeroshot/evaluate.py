"""
Head-to-head evaluation for Multilingual Zero-Shot NLI across 4 strictly held-out benchmarks:
  1. XNLI 15-Language official test (6,000 examples across 15 languages!)
  2. MNLI validation_mismatched (3,000 examples, cross-genre)
  3. ANLI R1+R2+R3 official test (3,200 adversarial NLI examples!)
  4. WANLI official test (3,000 challenging reasoning examples!)

Head-to-head against top Hugging Face Zero-Shot NLI leaders:
  - MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (279M, 3.5M+ dl/mo)
  - joeddav/xlm-roberta-large-xnli (560M, 1M+ dl/mo)
  - MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (184M, English-only)
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def build_label_remap(model):
    """Map any model's id2label ordering cleanly onto canonical {0: entailment, 1: neutral, 2: contradiction}."""
    id2l = {int(k): str(v).lower() for k, v in (getattr(model.config, "id2label", {}) or {}).items()}
    remap = {}
    for idx, name in id2l.items():
        if "entail" in name:
            remap[idx] = 0
        elif "neutral" in name:
            remap[idx] = 1
        elif "contra" in name:
            remap[idx] = 2
    if len(remap) != 3:
        remap = {0: 0, 1: 1, 2: 2}
    return remap


def eval_split(model, tok, rows, remap, max_length=512, batch_size=64, device="cuda"):
    preds = []
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    for i in range(0, len(rows), batch_size):
        b = rows[i : i + batch_size]
        enc = tok(
            [r["premise"] for r in b],
            [r["hypothesis"] for r in b],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
            logits = model(**enc).logits.float()
        raw = torch.argmax(logits, dim=-1).cpu().tolist()
        preds.extend([remap.get(x, x) for x in raw])
    elapsed = time.time() - t0
    y_true = [int(r["label"]) for r in rows]
    return float(accuracy_score(y_true, preds)), preds, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/nli_unified")
    parser.add_argument("--out", type=str, default="evals/nli_eval_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)
    splits = {}
    for bn in ["xnli_15lang_test", "mnli_mismatched_test", "anli_test", "wanli_test"]:
        p = data_dir / f"{bn}.jsonl"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                splits[bn] = [json.loads(l) for l in f if l.strip()]
            print(f"Loaded {bn}: {len(splits[bn])}", flush=True)

    results = {}
    for spec in args.models:
        name, model_path = spec.split("=", 1)
        print("=" * 85, flush=True)
        print(f"Evaluating NLI / Zero-Shot: {name} ({model_path})", flush=True)
        tok = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            torch_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32,
        ).to(device).eval()
        remap = build_label_remap(model)
        n_params = sum(p.numel() for p in model.parameters())
        max_pos = getattr(model.config, "max_position_embeddings", 512)
        eval_max_len = min(1024, max_pos if max_pos > 514 else 512)

        m_res = {"model_path": model_path, "num_parameters": n_params, "eval_max_length": eval_max_len, "benchmarks": {}}
        accs = []
        for bn, rows in splits.items():
            acc, preds, elapsed = eval_split(model, tok, rows, remap, max_length=eval_max_len, batch_size=64, device=device)
            accs.append(acc)
            entry = {"n": len(rows), "accuracy": round(acc, 4), "docs_per_sec": round(len(rows) / max(elapsed, 1e-6), 1)}
            if bn == "xnli_15lang_test":
                by_lg = defaultdict(lambda: ([], []))
                for r, pr in zip(rows, preds):
                    by_lg[r["lang"]][0].append(int(r["label"]))
                    by_lg[r["lang"]][1].append(int(pr))
                entry["per_language_acc"] = {lg: round(float(accuracy_score(ys, ps)), 4) for lg, (ys, ps) in sorted(by_lg.items())}
            m_res["benchmarks"][bn] = entry
            print(f"  [{bn:22s}] Acc={acc:.4f} | {entry['docs_per_sec']} docs/s", flush=True)

        m_res["macro_accuracy"] = round(float(np.mean(accs)), 4)
        print(f"  ==> MACRO ACCURACY (4 benchmarks): {m_res['macro_accuracy']:.4f}", flush=True)
        results[name] = m_res
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
        del model
        torch.cuda.empty_cache()

    print(f"Saved NLI eval results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
