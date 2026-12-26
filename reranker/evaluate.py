"""
Head-to-head evaluation for Multilingual Long-Context Cross-Encoder Rerankers.

Evaluates our mmBERT rerankers alongside top Hugging Face leaders:
  - BAAI/bge-reranker-v2-m3 (568M XLM-R, 12.8M dl/mo)
  - Alibaba-NLP/gte-reranker-modernbert-base (149M ModernBERT, 1.09M dl/mo, English-only)
  - Horizon-Labs/multilingual-reranker-small (141M mmBERT, 87k dl/mo, 384-tok trained)

Across 4 strictly held-out benchmarks:
  1. BEIR SciFact (100% unseen zero-shot) — BM25 top-50 reranking NDCG@10 & MRR@10
  2. BEIR NFCorpus (100% unseen zero-shot biomedical) — BM25 top-50 reranking NDCG@10 & MRR@10
  3. BEIR FiQA (100% unseen zero-shot financial) — BM25 top-50 reranking NDCG@10 & MRR@10
  4. MLDR 13-Language Long-Document held-out test — Pairwise ranking accuracy (positive > hard negative)
     overall AND per-language!
"""
import argparse
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def simple_tok(text: str):
    return re.findall(r"\w+", text.lower())


def ndcg_at_k(relevances, k=10):
    rel = np.asarray(relevances[:k], dtype=np.float64)
    if rel.size == 0:
        return 0.0
    dcg = np.sum((2.0 ** rel - 1.0) / np.log2(np.arange(2, rel.size + 2)))
    ideal = np.sort(relevances)[::-1][:k]
    idcg = np.sum((2.0 ** ideal - 1.0) / np.log2(np.arange(2, ideal.size + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0


def mrr_at_k(relevances, k=10):
    for i, r in enumerate(relevances[:k]):
        if r > 0:
            return 1.0 / (i + 1)
    return 0.0


def build_beir_candidates(beir_name: str, top_k: int = 50, max_queries: int = 350):
    """Retrieve BM25 top-k candidate documents per BEIR test query (strictly zero-shot)."""
    corpus_ds = load_dataset(f"BeIR/{beir_name}", "corpus", split="corpus")
    queries_ds = load_dataset(f"BeIR/{beir_name}", "queries", split="queries")
    qrels_ds = load_dataset(f"BeIR/{beir_name}-qrels", split="test")

    corpus_ids = []
    corpus_texts = []
    corpus_tokens = []
    for r in corpus_ds:
        cid = str(r["_id"])
        txt = ((r.get("title") or "") + " " + (r.get("text") or "")).strip()
        corpus_ids.append(cid)
        corpus_texts.append(txt)
        corpus_tokens.append(simple_tok(txt))

    q_map = {str(r["_id"]): str(r["text"]) for r in queries_ds}
    qrels = defaultdict(dict)
    for r in qrels_ds:
        qid = str(r["query-id"])
        cid = str(r["corpus-id"])
        sc = float(r["score"])
        if sc > 0:
            qrels[qid][cid] = sc

    bm25 = BM25Okapi(corpus_tokens)
    eval_items = []
    qids = sorted(qrels.keys())[:max_queries]
    for qid in qids:
        qtext = q_map.get(qid)
        if not qtext:
            continue
        scores = bm25.get_scores(simple_tok(qtext))
        top_idx = np.argsort(scores)[::-1][:top_k]
        cand_ids = [corpus_ids[i] for i in top_idx]
        cand_texts = [corpus_texts[i] for i in top_idx]
        cand_rels = [qrels[qid].get(cid, 0.0) for cid in cand_ids]
        if sum(cand_rels) == 0:
            continue
        eval_items.append({
            "qid": qid,
            "query": qtext,
            "cand_texts": cand_texts,
            "cand_rels": cand_rels,
            "all_gold_rels": list(qrels[qid].values()),
        })
    # Also compute BM25 baseline NDCG@10 / MRR@10
    bm25_ndcg = float(np.mean([ndcg_at_k(it["cand_rels"], 10) for it in eval_items]))
    bm25_mrr = float(np.mean([mrr_at_k(it["cand_rels"], 10) for it in eval_items]))
    print(f"  BEIR/{beir_name}: {len(eval_items)} queries (top-{top_k} BM25 baseline NDCG@10={bm25_ndcg:.4f}, MRR@10={bm25_mrr:.4f})", flush=True)
    return eval_items, {"ndcg10": round(bm25_ndcg, 4), "mrr10": round(bm25_mrr, 4)}


def score_pairs(model, tokenizer, pairs, max_length=1024, batch_size=64, device="cuda"):
    scores = []
    t0 = time.time()
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        qs = [p[0] for p in batch]
        ps = [p[1] for p in batch]
        enc = tokenizer(
            qs,
            ps,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(**enc).logits.float()
        if logits.ndim == 2 and logits.shape[-1] == 1:
            sc = logits.squeeze(-1).cpu().numpy()
        elif logits.ndim == 2 and logits.shape[-1] >= 2:
            sc = logits[:, -1].cpu().numpy()
        else:
            sc = logits.reshape(-1).cpu().numpy()
        scores.append(sc)
    return np.concatenate(scores, axis=0), time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/reranker_unified")
    parser.add_argument("--out", type=str, default="evals/reranker_eval_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Building BM25 top-50 candidate pools for BEIR SciFact, NFCorpus, FiQA...", flush=True)
    beir_sets = {}
    bm25_baselines = {}
    for b in ["scifact", "nfcorpus", "fiqa"]:
        items, bm = build_beir_candidates(b, top_k=50, max_queries=350)
        beir_sets[b] = items
        bm25_baselines[b] = bm

    mldr_path = Path(args.data_dir) / "mldr_heldout_triplets.jsonl"
    with open(mldr_path, encoding="utf-8") as f:
        mldr_rows = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(mldr_rows)} held-out MLDR 13-language long-doc triplets.", flush=True)

    results = {"bm25_baseline": bm25_baselines}

    for spec in args.models:
        name, model_path = spec.split("=", 1)
        print("=" * 85, flush=True)
        print(f"Evaluating Reranker: {name} ({model_path})", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        ).to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        max_pos = getattr(model.config, "max_position_embeddings", 512)
        if "horizon" in model_path.lower():
            eval_max_len = 512  # Horizon trained at 384, supports up to 512/8k
        else:
            eval_max_len = min(1024, max_pos)

        m_res = {
            "model_path": model_path,
            "num_parameters": n_params,
            "eval_max_length": eval_max_len,
            "beir": {},
        }
        beir_ndcgs = []
        for b_name, items in beir_sets.items():
            flat_pairs = [(it["query"], txt) for it in items for txt in it["cand_texts"]]
            flat_scores, elapsed = score_pairs(model, tokenizer, flat_pairs, max_length=eval_max_len, batch_size=64, device=device)
            ndcgs, mrrs = [], []
            offset = 0
            for it in items:
                k = len(it["cand_texts"])
                sc = flat_scores[offset : offset + k]
                offset += k
                order = np.argsort(sc)[::-1]
                ranked_rels = [it["cand_rels"][i] for i in order]
                # Ideal DCG uses true gold relevances across entire corpus
                dcg = sum((2.0 ** r - 1.0) / math.log2(i + 2) for i, r in enumerate(ranked_rels[:10]))
                ideal = sorted(it["all_gold_rels"], reverse=True)[:10]
                idcg = sum((2.0 ** r - 1.0) / math.log2(i + 2) for i, r in enumerate(ideal))
                ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
                mrrs.append(mrr_at_k(ranked_rels, 10))
            nd = float(np.mean(ndcgs))
            mr = float(np.mean(mrrs))
            beir_ndcgs.append(nd)
            m_res["beir"][b_name] = {
                "ndcg10": round(nd, 4),
                "mrr10": round(mr, 4),
                "pairs_per_sec": round(len(flat_pairs) / max(elapsed, 1e-6), 1),
            }
            print(f"  [BEIR/{b_name:10s}] NDCG@10={nd:.4f} MRR@10={mr:.4f} | {m_res['beir'][b_name]['pairs_per_sec']} pairs/s", flush=True)

        m_res["beir_macro_ndcg10"] = round(float(np.mean(beir_ndcgs)), 4)

        # MLDR 13-language long-document pairwise accuracy (pos score > neg score)
        pos_pairs = [(r["query"], r["positive"][:4500]) for r in mldr_rows]
        neg_pairs = [(r["query"], r["negative"][:4500]) for r in mldr_rows]
        p_sc, t1 = score_pairs(model, tokenizer, pos_pairs, max_length=eval_max_len, batch_size=32, device=device)
        n_sc, t2 = score_pairs(model, tokenizer, neg_pairs, max_length=eval_max_len, batch_size=32, device=device)
        wins = (p_sc > n_sc).astype(float)
        per_lang = {}
        for lg in sorted({r["lang"] for r in mldr_rows}):
            idxs = [i for i, r in enumerate(mldr_rows) if r["lang"] == lg]
            per_lang[lg] = round(float(np.mean(wins[idxs])), 4)
        m_res["mldr_13lang"] = {
            "n_triplets": len(mldr_rows),
            "pairwise_acc": round(float(np.mean(wins)), 4),
            "per_language": per_lang,
            "pairs_per_sec": round(2 * len(mldr_rows) / max(t1 + t2, 1e-6), 1),
        }
        print(f"  [MLDR 13-lang ] Pairwise Acc={m_res['mldr_13lang']['pairwise_acc']:.4f} | BEIR Macro NDCG@10={m_res['beir_macro_ndcg10']:.4f}", flush=True)

        results[name] = m_res
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))

        del model
        torch.cuda.empty_cache()

    print(f"Saved reranker eval results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
