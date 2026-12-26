"""
Build a Listwise Group-Structured Multilingual Long-Context Reranker v2 Dataset:
  1. Horizon-Labs/multilingual-rerank-distill (ODC-By): ALL available queries (up to 150k)
     grouped as K=8 candidates per query with exact raw Qwen3-Reranker-4B teacher logits
     (top-1 + 5 hardest negatives + 2 lower negatives for crisp listwise KL distillation!).
  2. sentence-transformers/mldr (13 languages, 1,024-tok long docs): strictly identical
     seed=42 15% held-out split; train triplets expanded to K=8 groups (1 pos + 1 hard neg
     + 6 in-language random negatives) for strong 1,024-token multilingual ranking.
  3. sentence-transformers/msmarco-bm25: 15,000 hard-negative English K=8 groups.

BEIR (SciFact, NFCorpus, FiQA) remains 100% unseen / strictly zero-shot!
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_dataset

MLDR_LANGS = ["ar", "de", "en", "es", "fr", "hi", "it", "ja", "ko", "pt", "ru", "th", "zh"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/reranker_v2_listwise")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-distill-queries", type=int, default=150000)
    parser.add_argument("--msmarco-groups", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    K = args.group_size
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_groups = []
    val_groups = []

    # 1. Horizon-Labs/multilingual-rerank-distill (listwise K-candidate groups)
    print("Loading Horizon-Labs/multilingual-rerank-distill...", flush=True)
    p_ds = load_dataset("Horizon-Labs/multilingual-rerank-distill", "passages", split="train")
    pid_to_text = {int(r["pid"]): r["text"] for r in p_ds}
    print(f"  Indexed {len(pid_to_text):,} passages.", flush=True)

    q_ds = load_dataset("Horizon-Labs/multilingual-rerank-distill", "queries", split="train").shuffle(seed=args.seed)
    n_q = min(args.max_distill_queries, len(q_ds))
    print(f"  Total queries in dataset={len(q_ds):,}, using {n_q:,}...", flush=True)

    n_dist = 0
    for idx in range(n_q):
        r = q_ds[idx]
        query = (r["query"] or "").strip()
        if len(query) < 4:
            continue
        c_pids = r["candidate_pids"]
        t_scores = r["teacher_scores"]
        if not c_pids or len(c_pids) != len(t_scores):
            continue
        scored = []
        for pid, sc in zip(c_pids, t_scores):
            txt = pid_to_text.get(int(pid))
            if txt:
                scored.append((float(sc), txt[:4000]))
        if len(scored) < K:
            continue
        scored.sort(key=lambda x: -x[0])
        # Top-1 + next (K-3) hardest negatives + 2 random lower-ranked negatives
        picks = scored[: K - 2]
        rest = scored[K - 2 :]
        if len(rest) >= 2:
            picks.extend(rng.sample(rest, 2))
        else:
            picks = scored[:K]
        rng.shuffle(picks)

        row = {
            "query": query,
            "passages": [t for _, t in picks],
            "teacher_logits": [float(s) for s, _ in picks],
            "is_soft": True,
            "source": "rerank_distill",
            "lang": str(r.get("qlang") or "multi")[:8],
        }
        if idx < 1200:
            val_groups.append(row)
        else:
            train_groups.append(row)
        n_dist += 1
    print(f"  Added {n_dist:,} listwise soft-distilled groups (K={K}).", flush=True)
    del pid_to_text

    # 2. sentence-transformers/mldr (13-language 1,024-tok long docs, exact same seed=42 15% test holdout!)
    print("Loading sentence-transformers/mldr (13 languages, keeping exact v1 test holdout)...", flush=True)
    n_mldr = 0
    for lg in MLDR_LANGS:
        try:
            ds = load_dataset("sentence-transformers/mldr", f"{lg}-triplet", split="train").shuffle(seed=args.seed)
        except Exception as e:
            print(f"  Skipping mldr {lg}: {e}", flush=True)
            continue
        n_tot = len(ds)
        n_test = max(100, int(n_tot * 0.15))
        n_val = max(40, int(n_tot * 0.05))
        # Collect train/val pool for in-language random negatives (strictly excluding test!)
        train_items = []
        val_items = []
        for i, r in enumerate(ds):
            if i < n_test:
                continue
            q = (r["anchor"] or "").strip()
            pos = (r["positive"] or "").strip()[:4500]
            neg = (r["negative"] or "").strip()[:4500]
            if not q or not pos or not neg:
                continue
            if i < n_test + n_val:
                val_items.append((q, pos, neg))
            else:
                train_items.append((q, pos, neg))
        neg_pool = [neg for _, _, neg in train_items] + [pos for _, pos, _ in train_items]
        if len(neg_pool) < K:
            continue
        for dest, items in ((val_groups, val_items), (train_groups, train_items)):
            for q, pos, hneg in items:
                extras = []
                while len(extras) < K - 2:
                    cand = rng.choice(neg_pool)
                    if cand != pos and cand != hneg:
                        extras.append(cand)
                passages = [pos, hneg] + extras
                logits = [6.0, -5.0] + [-6.0] * (K - 2)
                order = list(range(K))
                rng.shuffle(order)
                dest.append({
                    "query": q,
                    "passages": [passages[j] for j in order],
                    "teacher_logits": [logits[j] for j in order],
                    "is_soft": False,
                    "source": "mldr_long",
                    "lang": lg,
                })
                if dest is train_groups:
                    n_mldr += 1
    print(f"  Added {n_mldr:,} MLDR 13-lang long-doc groups (K={K}).", flush=True)

    # 3. sentence-transformers/msmarco-bm25 (hard English negatives)
    print("Loading sentence-transformers/msmarco-bm25...", flush=True)
    ms = load_dataset("sentence-transformers/msmarco-bm25", "triplet", split="train").shuffle(seed=args.seed)
    n_ms = min(args.msmarco_groups, len(ms))
    ms_items = []
    for i in range(n_ms):
        r = ms[i]
        q = (r["query"] or "").strip()
        pos = (r["positive"] or "").strip()[:3500]
        neg = (r["negative"] or "").strip()[:3500]
        if q and pos and neg:
            ms_items.append((q, pos, neg))
    ms_pool = [neg for _, _, neg in ms_items]
    for i, (q, pos, hneg) in enumerate(ms_items):
        extras = [rng.choice(ms_pool) for _ in range(K - 2)]
        passages = [pos, hneg] + extras
        logits = [6.0, -5.0] + [-6.0] * (K - 2)
        order = list(range(K))
        rng.shuffle(order)
        row = {
            "query": q,
            "passages": [passages[j] for j in order],
            "teacher_logits": [logits[j] for j in order],
            "is_soft": False,
            "source": "msmarco_bm25",
            "lang": "en",
        }
        if i < 300:
            val_groups.append(row)
        else:
            train_groups.append(row)

    rng.shuffle(train_groups)
    rng.shuffle(val_groups)

    meta = {
        "group_size": K,
        "train_groups": len(train_groups),
        "train_total_pairs": len(train_groups) * K,
        "val_groups": len(val_groups),
        "source_counts": dict(Counter(r["source"] for r in train_groups)),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    feats = Features({
        "query": Value("large_string"),
        "passages": Sequence(Value("large_string")),
        "teacher_logits": Sequence(Value("float32")),
        "is_soft": Value("bool"),
        "source": Value("string"),
        "lang": Value("string"),
    })
    DatasetDict({
        "train": Dataset.from_list(train_groups, features=feats),
        "validation": Dataset.from_list(val_groups, features=feats),
    }).save_to_disk(str(out_dir / "hf_dataset"))
    print("Saved Reranker v2 listwise dataset:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
