"""
Build a unified, commercially permissive, long-context (up to 1,024 tokens)
Multilingual Reranker training dataset combining:
  1. Horizon-Labs/multilingual-rerank-distill (ODC-By): soft Qwen3-Reranker-4B
     probabilities across 40+ languages (1 positive + top-3 hardest negatives per query)
  2. sentence-transformers/mldr (MIT/Apache): 13-language LONG-DOCUMENT retrieval
     triplets (ar, de, en, es, fr, hi, it, ja, ko, pt, ru, th, zh), holding out
     15% of every language strictly for our held-out multilingual long-doc eval!
  3. sentence-transformers/msmarco-bm25 (triplet): 60,000 hard-negative English pairs.

Every training example stores (query, passage, label: float in [0, 1], source, lang).
BEIR (SciFact, NFCorpus, FiQA) is 100% unseen / zero-shot held-out!
"""
import argparse
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)

MLDR_LANGS = ["ar", "de", "en", "es", "fr", "hi", "it", "ja", "ko", "pt", "ru", "th", "zh"]


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/reranker_unified")
    parser.add_argument("--distill-queries", type=int, default=45000)
    parser.add_argument("--msmarco-triplets", type=int, default=35000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    val_rows = []
    mldr_test_triplets = []

    # 1. Horizon-Labs/multilingual-rerank-distill (40+ languages, Qwen3-Reranker-4B logits)
    print("Loading Horizon-Labs/multilingual-rerank-distill (passages + queries)...", flush=True)
    p_ds = load_dataset("Horizon-Labs/multilingual-rerank-distill", "passages", split="train")
    pid_to_text = {}
    for r in p_ds:
        pid_to_text[int(r["pid"])] = r["text"]
    print(f"  Indexed {len(pid_to_text):,} passages.", flush=True)

    q_ds = load_dataset("Horizon-Labs/multilingual-rerank-distill", "queries", split="train").shuffle(seed=args.seed)
    n_q = min(args.distill_queries, len(q_ds))
    n_dist_pairs = 0
    for idx in range(n_q):
        r = q_ds[idx]
        query = (r["query"] or "").strip()
        if len(query) < 4:
            continue
        c_pids = r["candidate_pids"]
        t_scores = r["teacher_scores"]
        if not c_pids or len(c_pids) != len(t_scores):
            continue
        # Pair up and sort by teacher score descending: pick top-1 positive + 2 hardest negatives + 1 random negative
        scored = []
        for pid, sc in zip(c_pids, t_scores):
            txt = pid_to_text.get(int(pid))
            if txt:
                scored.append((float(sc), txt))
        if len(scored) < 2:
            continue
        scored.sort(key=lambda x: -x[0])
        picks = [scored[0]]  # highest scoring candidate
        # Hardest negatives (next 2) + 1 lower negative for calibration
        picks.extend(scored[1:3])
        if len(scored) > 4:
            picks.append(rng.choice(scored[4:]))

        dest = val_rows if idx < 1000 else train_rows
        lang = str(r.get("qlang") or "multi")[:8]
        for sc, txt in picks:
            dest.append({
                "query": query,
                "passage": txt[:4500],
                "label": float(sigmoid(sc)),
                "source": "rerank_distill",
                "lang": lang,
            })
            n_dist_pairs += 1
    print(f"  Added {n_dist_pairs:,} soft-distilled multilingual pairs.", flush=True)
    del pid_to_text

    # 2. sentence-transformers/mldr (13 languages LONG DOCUMENTS! Hold out 15% per lang for eval!)
    print("Loading sentence-transformers/mldr (13 languages long-document triplets)...", flush=True)
    n_mldr_tr = 0
    for lg in MLDR_LANGS:
        try:
            ds = load_dataset("sentence-transformers/mldr", f"{lg}-triplet", split="train").shuffle(seed=args.seed)
        except Exception as e:
            print(f"  Skipping mldr {lg}: {e}", flush=True)
            continue
        n_tot = len(ds)
        n_test = max(100, int(n_tot * 0.15))
        n_val = max(40, int(n_tot * 0.05))
        for i, r in enumerate(ds):
            q = (r["anchor"] or "").strip()
            pos = (r["positive"] or "").strip()
            neg = (r["negative"] or "").strip()
            if not q or not pos or not neg:
                continue
            if i < n_test:
                mldr_test_triplets.append({"query": q, "positive": pos, "negative": neg, "lang": lg})
            elif i < n_test + n_val:
                val_rows.append({"query": q, "passage": pos[:4500], "label": 1.0, "source": "mldr_long", "lang": lg})
                val_rows.append({"query": q, "passage": neg[:4500], "label": 0.0, "source": "mldr_long", "lang": lg})
            else:
                # Upsample long-doc MLDR 2x so the reranker learns strong 512-1024 token long-doc matching!
                for _ in range(2):
                    train_rows.append({"query": q, "passage": pos[:4500], "label": 1.0, "source": "mldr_long", "lang": lg})
                    train_rows.append({"query": q, "passage": neg[:4500], "label": 0.0, "source": "mldr_long", "lang": lg})
                n_mldr_tr += 4
    with open(out_dir / "mldr_heldout_triplets.jsonl", "w", encoding="utf-8") as f:
        for row in mldr_test_triplets:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Added {n_mldr_tr:,} MLDR long-doc train pairs + {len(mldr_test_triplets):,} held-out test triplets.", flush=True)

    # 3. sentence-transformers/msmarco-bm25 (hard BM25 English negatives)
    print("Loading sentence-transformers/msmarco-bm25...", flush=True)
    ms = load_dataset("sentence-transformers/msmarco-bm25", "triplet", split="train").shuffle(seed=args.seed)
    n_ms = min(args.msmarco_triplets, len(ms))
    for i in range(n_ms):
        r = ms[i]
        q = (r["query"] or "").strip()
        pos = (r["positive"] or "").strip()
        neg = (r["negative"] or "").strip()
        if not q or not pos or not neg:
            continue
        dest = val_rows if i < 500 else train_rows
        dest.append({"query": q, "passage": pos[:4000], "label": 1.0, "source": "msmarco_bm25", "lang": "en"})
        dest.append({"query": q, "passage": neg[:4000], "label": 0.0, "source": "msmarco_bm25", "lang": "en"})

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    meta = {
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "mldr_heldout_triplets": len(mldr_test_triplets),
        "source_counts": dict(Counter(r["source"] for r in train_rows)),
        "top_langs": Counter(r["lang"] for r in train_rows).most_common(25),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    DatasetDict({
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(val_rows),
    }).save_to_disk(str(out_dir / "hf_dataset"))
    print("Saved unified reranker dataset:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
