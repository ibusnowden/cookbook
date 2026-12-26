"""
Build contamination-audited multilingual RAG Hallucination & Faithfulness dataset
from RAGTruth (train), HaluEval (Apache-2.0, qa/dialogue/summarization), and
XNLI (15 languages). Keeps RAGTruth test (2,700), HaluEval held-out (3,000),
and XNLI test (15 languages) strictly held out.
"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)


def pair_hash(context: str, claim: str) -> str:
    s = f"{context.strip()[:500]}|||{claim.strip()[:500]}".lower()
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:20]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/hallucination_unified")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    val_rows = []
    halueval_test_rows = []
    seen = set()
    test_hashes = set()

    # 1. Register RAGTruth test hashes
    rt_test = load_dataset("wandb/RAGTruth-processed", split="test")
    for r in rt_test:
        test_hashes.add(pair_hash(r["context"] or "", r["output"] or ""))

    def add_row(dest, context, claim, label, source, lang="en"):
        context = (context or "").strip()
        claim = (claim or "").strip()
        if len(context) < 10 or len(claim) < 5:
            return False
        h = pair_hash(context, claim)
        if h in test_hashes or h in seen:
            return False
        seen.add(h)
        dest.append({
            "context": context,
            "claim": claim,
            "label": int(label),  # 1 = FAITHFUL, 0 = HALLUCINATED
            "source": source,
            "lang": lang,
        })
        return True

    # 2. RAGTruth train (upsampled 2x since it is real-world RAG gold data)
    print("Processing wandb/RAGTruth-processed train...", flush=True)
    rt_tr = load_dataset("wandb/RAGTruth-processed", split="train").shuffle(seed=args.seed)
    n_rt_tr = n_rt_va = 0
    for i, r in enumerate(rt_tr):
        hlp = r.get("hallucination_labels_processed") or {}
        is_hall = (hlp.get("evident_conflict", 0) > 0) or (hlp.get("baseless_info", 0) > 0)
        label = 0 if is_hall else 1
        ctx = r["context"] or ""
        if r.get("query"):
            ctx = f"Question/Task: {r['query']}\n\nContext:\n{ctx}"
        dest = val_rows if i < 1200 else train_rows
        if add_row(dest, ctx, r["output"] or "", label, f"ragtruth_{r.get('task_type', 'rag')}", "en"):
            if dest is val_rows:
                n_rt_va += 1
            else:
                n_rt_tr += 1
                train_rows.append(train_rows[-1])  # 2x weight for real RAGTruth
    print(f"  Added {n_rt_tr} unique ({n_rt_tr*2} weighted) train, {n_rt_va} val RAGTruth pairs.", flush=True)

    # 3. HaluEval (Apache-2.0): qa, dialogue, summarization
    print("Processing pminervini/HaluEval (qa, dialogue, summarization)...", flush=True)
    for cfg in ["qa", "dialogue", "summarization"]:
        ds = load_dataset("pminervini/HaluEval", cfg, split="data").shuffle(seed=args.seed)
        n_test = 500  # 500 * 2 = 1,000 test pairs per config (3,000 total held-out)
        n_val = 250   # 500 val pairs per config
        for idx, r in enumerate(ds):
            if cfg == "qa":
                ctx = f"Knowledge: {r['knowledge']}\nQuestion: {r['question']}"
                pos, neg = r["right_answer"], r["hallucinated_answer"]
            elif cfg == "dialogue":
                ctx = f"Knowledge: {r['knowledge']}\nDialogue:\n{r['dialogue_history']}"
                pos, neg = r["right_response"], r["hallucinated_response"]
            else:
                ctx = r["document"]
                pos, neg = r["right_summary"], r["hallucinated_summary"]

            if idx < n_test:
                test_hashes.add(pair_hash(ctx, pos))
                test_hashes.add(pair_hash(ctx, neg))
                halueval_test_rows.append({"context": ctx, "claim": pos, "label": 1, "source": f"halueval_{cfg}", "lang": "en"})
                halueval_test_rows.append({"context": ctx, "claim": neg, "label": 0, "source": f"halueval_{cfg}", "lang": "en"})
            elif idx < n_test + n_val:
                add_row(val_rows, ctx, pos, 1, f"halueval_{cfg}", "en")
                add_row(val_rows, ctx, neg, 0, f"halueval_{cfg}", "en")
            else:
                add_row(train_rows, ctx, pos, 1, f"halueval_{cfg}", "en")
                add_row(train_rows, ctx, neg, 0, f"halueval_{cfg}", "en")
    with open(out_dir / "halueval_heldout_test.jsonl", "w", encoding="utf-8") as f:
        for row in halueval_test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Saved {len(halueval_test_rows)} held-out HaluEval test pairs.", flush=True)

    # 4. XNLI multilingual (15 languages: entailment -> 1 FAITHFUL, neutral/contradiction -> 0 UNSUPPORTED/HALLUCINATED)
    print("Processing facebook/xnli (15 languages)...", flush=True)
    xnli_langs = ["ar", "bg", "de", "el", "en", "es", "fr", "hi", "ru", "sw", "th", "tr", "ur", "vi", "zh"]
    xnli_tr = load_dataset("facebook/xnli", "all_languages", split="train").shuffle(seed=args.seed)
    n_pos_per_lang = 1500
    n_neg_per_lang = 1500
    pos_counts = Counter()
    neg_counts = Counter()
    for r in xnli_tr:
        if all(pos_counts[l] >= n_pos_per_lang and neg_counts[l] >= n_neg_per_lang for l in xnli_langs):
            break
        nli_lbl = int(r["label"])
        faith_lbl = 1 if nli_lbl == 0 else 0  # 0=entailment -> FAITHFUL, 1/2 -> UNSUPPORTED/HALLUCINATED
        prem_dict = r["premise"]
        hyp_langs = r["hypothesis"]["language"]
        hyp_trans = r["hypothesis"]["translation"]
        hyp_map = dict(zip(hyp_langs, hyp_trans))
        # Pick 1 language that still needs this class to keep cross-lingual diversity high without exact duplicates
        candidates = [
            lg for lg in xnli_langs
            if (pos_counts[lg] < n_pos_per_lang if faith_lbl == 1 else neg_counts[lg] < n_neg_per_lang)
            and lg in prem_dict and lg in hyp_map
        ]
        if not candidates:
            continue
        lg = rng.choice(candidates)
        if add_row(train_rows, prem_dict[lg], hyp_map[lg], faith_lbl, "xnli_multi", lg):
            if faith_lbl == 1:
                pos_counts[lg] += 1
            else:
                neg_counts[lg] += 1

    # XNLI validation (for monitoring multilingual generalization during training)
    xnli_va = load_dataset("facebook/xnli", "all_languages", split="validation").shuffle(seed=args.seed)
    n_xv = 0
    for r in xnli_va:
        if n_xv >= 1500:
            break
        faith_lbl = 1 if int(r["label"]) == 0 else 0
        lg = rng.choice(xnli_langs)
        hyp_map = dict(zip(r["hypothesis"]["language"], r["hypothesis"]["translation"]))
        if lg in r["premise"] and lg in hyp_map:
            if add_row(val_rows, r["premise"][lg], hyp_map[lg], faith_lbl, "xnli_val", lg):
                n_xv += 1

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    meta = {
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "train_label_dist": dict(Counter(r["label"] for r in train_rows)),
        "val_label_dist": dict(Counter(r["label"] for r in val_rows)),
        "source_counts": dict(Counter(r["source"] for r in train_rows)),
        "lang_counts": dict(Counter(r["lang"] for r in train_rows)),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    DatasetDict({
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(val_rows),
    }).save_to_disk(str(out_dir / "hf_dataset"))
    print("Saved hallucination dataset:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
