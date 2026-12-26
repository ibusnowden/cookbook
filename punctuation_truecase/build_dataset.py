"""
Build a clean, permissive (Apache-2.0) 25+ language Joint Punctuation Restoration
& Truecasing dataset from OpenAssistant/oasst2 and CohereLabs/aya_dataset.

For every naturally punctuated & cased paragraph:
  1. Split into whitespace-delimited words, extracting:
     - Case tag: L (lower), C (Title/Capitalized), U (ALLCAPS, len>=2)
     - Trailing punctuation: O, PERIOD (. / 。), COMMA (, / ، / 、 / ，),
       QUESTION (? / ？ / ؟), EXCLAM (! / ！), COLON (: / ：),
       SEMICOLON (; / ； / ؛), DASH (- / — / –)
  2. Strip punctuation and lowercase the words to construct realistic ASR-like input.
  3. Keep OASST2 validation + Aya test splits strictly held out for zero-leakage eval!
"""
import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)

CASE_TAGS = ["L", "C", "U"]
PUNCT_TAGS = ["O", "PERIOD", "COMMA", "QUESTION", "EXCLAM", "COLON", "SEMICOLON", "DASH"]
LABELS = [f"{c}_{p}" for c in CASE_TAGS for p in PUNCT_TAGS]

PUNCT_CHAR_TO_TAG = {
    ".": "PERIOD", "。": "PERIOD",
    ",": "COMMA", "，": "COMMA", "、": "COMMA", "،": "COMMA",
    "?": "QUESTION", "？": "QUESTION", "؟": "QUESTION",
    "!": "EXCLAM", "！": "EXCLAM",
    ":": "COLON", "：": "COLON",
    ";": "SEMICOLON", "；": "SEMICOLON", "؛": "SEMICOLON",
    "-": "DASH", "—": "DASH", "–": "DASH",
}
STRIP_CHARS = "".join(PUNCT_CHAR_TO_TAG.keys()) + "\"'()[]{}«»„“”‘’`*_~"


def norm_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()[:20]


def text_to_words_and_labels(text: str):
    """Convert a clean punctuated text into (lowercased_words, joint_labels)."""
    # Skip code blocks, URLs, markdown tables
    if "```" in text or "http://" in text or "https://" in text or "|" in text:
        return None
    text = re.sub(r"\s+", " ", text).strip()
    raw_tokens = text.split(" ")
    if len(raw_tokens) < 12 or len(raw_tokens) > 220:
        return None

    words = []
    labels = []
    n_punct = 0
    for tok in raw_tokens:
        if not tok:
            continue
        # Detect trailing punctuation (strip closing quotes/parens first)
        t = tok.rstrip("\"'”’)]}»")
        punct = "O"
        if t and t[-1] in PUNCT_CHAR_TO_TAG:
            punct = PUNCT_CHAR_TO_TAG[t[-1]]
            n_punct += 1
        # Core clean word
        core = tok.strip(STRIP_CHARS)
        # Skip tokens with weird internal symbols or empty
        if not core or len(core) > 40:
            continue
        if any(ch in core for ch in "{}[]<>=/\\@#$%^&*"):
            return None

        # Case tag
        alpha_chars = [c for c in core if c.isalpha()]
        if len(alpha_chars) >= 2 and all(c.isupper() for c in alpha_chars):
            case = "U"
        elif alpha_chars and core[0].isupper():
            case = "C"
        else:
            case = "L"

        words.append(core.lower())
        labels.append(f"{case}_{punct}")

    if len(words) < 12 or n_punct < 2:
        return None
    return words, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/punct_unified")
    parser.add_argument("--max-train", type=int, default=140000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    val_rows = []
    test_rows = []
    seen = set()
    test_hashes = set()

    def process_split(ds_iter, text_col, lang_col, dest, limit, source_name, register_test=False):
        added = 0
        for r in ds_iter:
            if added >= limit:
                break
            raw = r.get(text_col) or ""
            # Split long documents into natural paragraphs
            for para in raw.split("\n"):
                para = para.strip()
                if len(para) < 60 or len(para) > 1500:
                    continue
                parsed = text_to_words_and_labels(para)
                if parsed is None:
                    continue
                words, labels = parsed
                h = norm_hash(" ".join(words))
                if register_test:
                    if h in test_hashes:
                        continue
                    test_hashes.add(h)
                else:
                    if h in test_hashes or h in seen:
                        continue
                    seen.add(h)
                lg = str(r.get(lang_col) or "en").lower()[:5]
                dest.append({
                    "words": words,
                    "labels": labels,
                    "lang": lg,
                    "source": source_name,
                })
                added += 1
                if added >= limit:
                    break
        return added

    # 1. Held-out test sets FIRST (OASST2 validation + Aya test)
    print("Building strictly held-out test sets (OASST2 validation + Aya test)...", flush=True)
    oasst_va = load_dataset("OpenAssistant/oasst2", split="validation").shuffle(seed=args.seed)
    n_t1 = process_split(oasst_va, "text", "lang", test_rows, 3000, "oasst2_val_heldout", register_test=True)
    aya_te = load_dataset("CohereLabs/aya_dataset", split="test").shuffle(seed=args.seed)
    n_t2 = process_split(aya_te, "targets", "language_code", test_rows, 1500, "aya_test_heldout", register_test=True)
    print(f"  Held-out test: {n_t1} OASST2 + {n_t2} Aya = {len(test_rows)} paragraphs.", flush=True)

    # 2. Training & validation from OASST2 train + Aya train
    print("Building multilingual train/val from OASST2 train & Aya train...", flush=True)
    oasst_tr = load_dataset("OpenAssistant/oasst2", split="train").shuffle(seed=args.seed)
    tmp_rows = []
    n_o = process_split(oasst_tr, "text", "lang", tmp_rows, 85000, "oasst2_train")
    aya_tr = load_dataset("CohereLabs/aya_dataset", split="train").shuffle(seed=args.seed)
    n_a1 = process_split(aya_tr, "targets", "language_code", tmp_rows, 45000, "aya_targets_train")
    n_a2 = process_split(aya_tr, "inputs", "language_code", tmp_rows, 15000, "aya_inputs_train")
    print(f"  Collected {n_o} OASST2 + {n_a1+n_a2} Aya = {len(tmp_rows)} paragraphs.", flush=True)

    rng.shuffle(tmp_rows)
    val_rows = tmp_rows[:3500]
    train_rows = tmp_rows[3500 : 3500 + args.max_train]

    meta = {
        "labels": LABELS,
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "test_size": len(test_rows),
        "train_langs_top20": Counter(r["lang"] for r in train_rows).most_common(20),
        "test_langs_top20": Counter(r["lang"] for r in test_rows).most_common(20),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    DatasetDict({
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(val_rows),
        "test": Dataset.from_list(test_rows),
    }).save_to_disk(str(out_dir / "hf_dataset"))
    print("Saved punctuation+truecasing dataset:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
