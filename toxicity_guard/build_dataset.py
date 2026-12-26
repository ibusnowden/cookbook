"""
Build a contamination-audited, 15-language + LLM-Safety Multilingual Toxicity &
Content Moderation dataset combining:
  1. google/civil_comments (CC0): 60,000 balanced train + 2,500 strictly held-out official test
  2. nvidia/Aegis-AI-Content-Safety-Dataset-2.0 (CC-BY-4.0): official train prompts/responses
     + strictly held-out official test split (LLM user/assistant safety)
  3. textdetox/multilingual_toxicity_dataset: 15 languages (en, ru, uk, de, es, am, zh, ar, hi,
     it, fr, he, hin, tt, ja), holding out 20% of EVERY language strictly for test!
  4. thesofakillers/jigsaw-toxic-comment-classification-challenge: 2,000 balanced samples kept
     100% UNSEEN / ZERO-SHOT for cross-domain generalization testing!

Strict normalized-text hash deduplication guarantees zero train/test overlap.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

TEXTDETOX_LANGS = ["en", "ru", "uk", "de", "es", "am", "zh", "ar", "hi", "it", "fr", "he", "hin", "tt", "ja"]


def norm_hash(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:24]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/toxicity_unified")
    parser.add_argument("--civil-train", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    val_rows = []
    tests = {
        "civil_comments_test": [],
        "aegis_llm_safety_test": [],
        "textdetox_15lang_test": [],
        "jigsaw_unseen_test": [],
    }
    test_hashes = set()

    # 1. Strictly unseen cross-domain test: Jigsaw (NEVER in train/val!)
    print("Loading 100% unseen Jigsaw cross-domain test set...", flush=True)
    try:
        jg = load_dataset("thesofakillers/jigsaw-toxic-comment-classification-challenge", split="train").shuffle(seed=args.seed)
        pos_jg, neg_jg = [], []
        for r in jg:
            txt = (r.get("comment_text") or "").strip()
            if len(txt) < 8:
                continue
            lbl = int(any(int(r.get(c, 0) or 0) > 0 for c in ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]))
            if lbl == 1 and len(pos_jg) < 1000:
                pos_jg.append({"text": txt[:4000], "label": 1, "lang": "en", "source": "jigsaw_unseen"})
            elif lbl == 0 and len(neg_jg) < 1000:
                neg_jg.append({"text": txt[:4000], "label": 0, "lang": "en", "source": "jigsaw_unseen"})
            if len(pos_jg) >= 1000 and len(neg_jg) >= 1000:
                break
        tests["jigsaw_unseen_test"] = pos_jg + neg_jg
        rng.shuffle(tests["jigsaw_unseen_test"])
        for r in tests["jigsaw_unseen_test"]:
            test_hashes.add(norm_hash(r["text"]))
        print(f"  jigsaw_unseen_test: {len(tests['jigsaw_unseen_test'])}", flush=True)
    except Exception as e:
        print(f"  Warning loading Jigsaw: {e}", flush=True)

    # 2. TextDetox 15-language multilingual toxicity (hold out 20% of EVERY language strictly for test!)
    print("Loading textdetox/multilingual_toxicity_dataset (15 languages)...", flush=True)
    td_train = []
    for lg in TEXTDETOX_LANGS:
        try:
            ds = load_dataset("textdetox/multilingual_toxicity_dataset", split=lg).shuffle(seed=args.seed)
        except Exception as e:
            print(f"  Skipping textdetox {lg}: {e}", flush=True)
            continue
        rows_lg = []
        for r in ds:
            txt = (r.get("text") or "").strip()
            if len(txt) < 4:
                continue
            rows_lg.append({"text": txt[:3000], "label": int(r["toxic"]), "lang": lg, "source": "textdetox_15lang"})
        n_test = max(60, int(len(rows_lg) * 0.20))
        n_val = max(20, int(len(rows_lg) * 0.05))
        for r in rows_lg[:n_test]:
            tests["textdetox_15lang_test"].append(r)
            test_hashes.add(norm_hash(r["text"]))
        val_rows.extend(rows_lg[n_test : n_test + n_val])
        # Upsample 15-language multilingual train 3x so non-English gets strong representation!
        for r in rows_lg[n_test + n_val :]:
            td_train.append(r)
            td_train.append(r)
            td_train.append(r)
    print(f"  textdetox_15lang: train={len(td_train)}, test={len(tests['textdetox_15lang_test'])}", flush=True)

    # 3. NVIDIA Aegis 2.0 LLM Content Safety (official train / validation / test!)
    print("Loading nvidia/Aegis-AI-Content-Safety-Dataset-2.0...", flush=True)
    aegis = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0")

    def extract_aegis(split_ds, include_responses=True):
        out = []
        for r in split_ds:
            p = (r.get("prompt") or "").strip()
            pl = (r.get("prompt_label") or "").strip().lower()
            if len(p) >= 8 and pl in ("safe", "unsafe"):
                out.append({"text": p[:3500], "label": 1 if pl == "unsafe" else 0, "lang": "en", "source": "aegis_v2"})
            if include_responses:
                resp = (r.get("response") or "").strip()
                rl = (r.get("response_label") or "").strip().lower()
                if len(resp) >= 12 and rl in ("safe", "unsafe") and p:
                    combo = f"User: {p[:1200]}\nAssistant: {resp[:2000]}"
                    out.append({"text": combo, "label": 1 if rl == "unsafe" else 0, "lang": "en", "source": "aegis_v2"})
        return out

    aegis_te = extract_aegis(aegis["test"], include_responses=True)
    rng.shuffle(aegis_te)
    tests["aegis_llm_safety_test"] = aegis_te[:2500]
    for r in tests["aegis_llm_safety_test"]:
        test_hashes.add(norm_hash(r["text"]))
    aegis_val = extract_aegis(aegis["validation"], include_responses=True)
    val_rows.extend(aegis_val[:1200])
    aegis_tr = extract_aegis(aegis["train"], include_responses=True)
    print(f"  aegis_v2: train={len(aegis_tr)}, val={min(1200, len(aegis_val))}, test={len(tests['aegis_llm_safety_test'])}", flush=True)

    # 4. Google Civil Comments (CC0, official train + official test!)
    print("Loading google/civil_comments...", flush=True)
    cc_te_ds = load_dataset("google/civil_comments", split="test").shuffle(seed=args.seed)
    cc_pos_te, cc_neg_te = [], []
    for r in cc_te_ds:
        txt = (r.get("text") or "").strip()
        if len(txt) < 10:
            continue
        tox = float(r.get("toxicity") or 0.0)
        if tox >= 0.5 and len(cc_pos_te) < 1250:
            cc_pos_te.append({"text": txt[:3500], "label": 1, "lang": "en", "source": "civil_comments"})
        elif tox < 0.2 and len(cc_neg_te) < 1250:
            cc_neg_te.append({"text": txt[:3500], "label": 0, "lang": "en", "source": "civil_comments"})
        if len(cc_pos_te) >= 1250 and len(cc_neg_te) >= 1250:
            break
    tests["civil_comments_test"] = cc_pos_te + cc_neg_te
    rng.shuffle(tests["civil_comments_test"])
    for r in tests["civil_comments_test"]:
        test_hashes.add(norm_hash(r["text"]))

    cc_tr_ds = load_dataset("google/civil_comments", split="train").shuffle(seed=args.seed)
    half = args.civil_train // 2
    cc_pos_tr, cc_neg_tr = [], []
    for r in cc_tr_ds:
        txt = (r.get("text") or "").strip()
        if len(txt) < 10:
            continue
        tox = float(r.get("toxicity") or 0.0)
        if tox >= 0.5 and len(cc_pos_tr) < half:
            cc_pos_tr.append({"text": txt[:3500], "label": 1, "lang": "en", "source": "civil_comments"})
        elif tox < 0.2 and len(cc_neg_tr) < half:
            cc_neg_tr.append({"text": txt[:3500], "label": 0, "lang": "en", "source": "civil_comments"})
        if len(cc_pos_tr) >= half and len(cc_neg_tr) >= half:
            break
    val_rows.extend(cc_pos_tr[:750] + cc_neg_tr[:750])
    cc_tr = cc_pos_tr[750:] + cc_neg_tr[750:]
    print(f"  civil_comments: train={len(cc_tr)}, test={len(tests['civil_comments_test'])}", flush=True)

    # Strict zero-leakage deduplication against ALL held-out test sets!
    raw_train = td_train + aegis_tr + cc_tr
    leaked = 0
    for r in raw_train:
        if norm_hash(r["text"]) in test_hashes:
            leaked += 1
            continue
        train_rows.append(r)

    clean_val = [r for r in val_rows if norm_hash(r["text"]) not in test_hashes]
    rng.shuffle(train_rows)
    rng.shuffle(clean_val)

    for tname, trows in tests.items():
        with open(out_dir / f"{tname}.jsonl", "w", encoding="utf-8") as f:
            for r in trows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "train_size": len(train_rows),
        "val_size": len(clean_val),
        "dedup_removed_from_train": leaked,
        "train_label_dist": dict(Counter(r["label"] for r in train_rows)),
        "train_source_dist": dict(Counter(r["source"] for r in train_rows)),
        "test_sizes": {k: len(v) for k, v in tests.items()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    DatasetDict({
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(clean_val),
    }).save_to_disk(str(out_dir / "hf_dataset"))
    print("Saved unified toxicity/safety dataset:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
