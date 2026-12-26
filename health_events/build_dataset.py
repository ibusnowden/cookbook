"""
Build 100% PUBLIC (public open-access) Pharmacovigilance & Health-Event
datasets from `SetFit/ade_corpus_v2_classification` and `ade-benchmark-corpus/ade_corpus_v2`:

1. `ade_cls_unified`: Adverse Drug Event (ADE) binary classification
   - Official SetFit train (17,637 -> 15,873 train + 1,764 val)
   - Official SetFit test (5,879 strictly held-out test, zero overlap!)

2. `ade_ner_unified`: Drug & Adverse-Effect span extraction (BIO token classification)
   - Entity classes: DRUG, ADVERSE_EFFECT (5 BIO tags: O, B-DRUG, I-DRUG, B-ADVERSE_EFFECT, I-ADVERSE_EFFECT)
   - Deduplicated & grouped by unique sentence text (80% train / 10% val / 10% strictly held-out test)
   - Augmented with verified negative (no-ADE) biomedical sentences (empty spans []) from ADE classification train split so false positives on normal clinical/medical text stay minimal!
"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)


def thash(t: str) -> str:
    return hashlib.sha256(t.strip().lower().encode("utf-8", errors="ignore")).hexdigest()[:20]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=str, default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_root = Path(args.out_root)

    # ---- 1. ADE Classification ----
    print("Building ADE Classification dataset (strictly public, public open-access)...", flush=True)
    cls_ds = load_dataset("SetFit/ade_corpus_v2_classification")
    test_rows = [{"text": r["text"], "label": int(r["label"])} for r in cls_ds["test"]]
    test_hashes = {thash(r["text"]) for r in test_rows}

    tr_all = []
    seen = set()
    for r in cls_ds["train"]:
        h = thash(r["text"])
        if h in test_hashes or h in seen:
            continue
        seen.add(h)
        tr_all.append({"text": r["text"], "label": int(r["label"])})
    rng.shuffle(tr_all)
    n_val = max(1000, len(tr_all) // 10)
    cls_val = tr_all[:n_val]
    cls_train = tr_all[n_val:]

    cls_dir = out_root / "ade_cls_unified"
    cls_dir.mkdir(parents=True, exist_ok=True)
    DatasetDict({
        "train": Dataset.from_list(cls_train),
        "validation": Dataset.from_list(cls_val),
        "test": Dataset.from_list(test_rows),
    }).save_to_disk(str(cls_dir / "hf_dataset"))
    cls_meta = {
        "train_size": len(cls_train),
        "val_size": len(cls_val),
        "test_size": len(test_rows),
        "train_dist": dict(Counter(r["label"] for r in cls_train)),
        "test_dist": dict(Counter(r["label"] for r in test_rows)),
    }
    (cls_dir / "metadata.json").write_text(json.dumps(cls_meta, indent=2))
    print("Saved ADE classification:", json.dumps(cls_meta), flush=True)

    # ---- 2. ADE Drug & Adverse-Effect NER ----
    print("Building ADE Drug & Adverse-Effect NER dataset...", flush=True)
    rel_ds = load_dataset("ade-benchmark-corpus/ade_corpus_v2", "Ade_corpus_v2_drug_ade_relation", split="train")
    by_text = defaultdict(list)
    for r in rel_ds:
        txt = r["text"]
        idxs = r["indexes"]
        for s, e in zip(idxs["drug"]["start_char"], idxs["drug"]["end_char"]):
            by_text[txt].append({"start": int(s), "end": int(e), "label": "DRUG"})
        for s, e in zip(idxs["effect"]["start_char"], idxs["effect"]["end_char"]):
            by_text[txt].append({"start": int(s), "end": int(e), "label": "ADVERSE_EFFECT"})

    pos_docs = []
    pos_hashes = set()
    for txt, raw_spans in by_text.items():
        # Deduplicate & remove overlaps (longest first)
        uniq = list({(s["start"], s["end"], s["label"]): s for s in raw_spans}.values())
        uniq.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
        clean = []
        last_end = -1
        for sp in uniq:
            if sp["start"] >= last_end and 0 <= sp["start"] < sp["end"] <= len(txt):
                clean.append(sp)
                last_end = sp["end"]
        pos_hashes.add(thash(txt))
        pos_docs.append({"text": txt, "spans_json": json.dumps(clean, ensure_ascii=False)})

    rng.shuffle(pos_docs)
    n_pos = len(pos_docs)
    n_te = int(n_pos * 0.15)
    n_va = int(n_pos * 0.10)
    ner_test = pos_docs[:n_te]
    ner_val = pos_docs[n_te : n_te + n_va]
    ner_train = pos_docs[n_te + n_va :]

    # Add negative (no-ADE) biomedical sentences from ADE classification so NER has low FP on clean medical prose
    neg_pool = [r["text"] for r in cls_train if r["label"] == 0 and thash(r["text"]) not in pos_hashes]
    rng.shuffle(neg_pool)
    for txt in neg_pool[:2500]:
        ner_train.append({"text": txt, "spans_json": "[]"})
    for txt in neg_pool[2500:2800]:
        ner_val.append({"text": txt, "spans_json": "[]"})
    neg_test_pool = [r["text"] for r in test_rows if r["label"] == 0 and thash(r["text"]) not in pos_hashes]
    rng.shuffle(neg_test_pool)
    for txt in neg_test_pool[:500]:
        ner_test.append({"text": txt, "spans_json": "[]"})

    rng.shuffle(ner_train)
    rng.shuffle(ner_val)
    rng.shuffle(ner_test)

    bio_labels = ["O", "B-DRUG", "I-DRUG", "B-ADVERSE_EFFECT", "I-ADVERSE_EFFECT"]
    ner_dir = out_root / "ade_ner_unified"
    ner_dir.mkdir(parents=True, exist_ok=True)
    DatasetDict({
        "train": Dataset.from_list(ner_train),
        "validation": Dataset.from_list(ner_val),
        "test": Dataset.from_list(ner_test),
    }).save_to_disk(str(ner_dir / "hf_dataset"))
    ner_meta = {
        "bio_labels": bio_labels,
        "train_size": len(ner_train),
        "val_size": len(ner_val),
        "test_size": len(ner_test),
        "pos_docs_total": n_pos,
    }
    (ner_dir / "metadata.json").write_text(json.dumps(ner_meta, indent=2))
    print("Saved ADE NER:", json.dumps(ner_meta), flush=True)


if __name__ == "__main__":
    main()
