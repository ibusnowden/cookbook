"""
Build a clean, permissive Multilingual Zero-Shot Classification / NLI dataset
(3-class: 0=entailment, 1=neutral, 2=contradiction — canonical HF zero-shot label mapping!):
  1. nyu-mll/multi_nli (MNLI): 120,000 train + official validation_matched & validation_mismatched
  2. facebook/anli (R1+R2+R3): adversarial hard NLI train + official R1/R2/R3 test splits!
  3. alisawuffles/WANLI: 60,000 challenging worker-AI NLI train + official test split!
  4. facebook/xnli (15 languages: ar, bg, de, el, en, es, fr, hi, ru, sw, th, tr, ur, vi, zh):
     official validation split (used for multilingual training/val? NO — keep XNLI test 100%
     STRICTLY HELD OUT ZERO-SHOT across ALL 15 languages, plus sample 15k multilingual
     translate-train from xnli-all or keep XNLI 15-lang 100% ZERO-SHOT CROSS-LINGUAL!)

Keeping XNLI 15-language test 100% ZERO-SHOT (only English MNLI+ANLI+WANLI + multilingual
XNLI validation? Wait: keeping XNLI 100% unseen tests true zero-shot cross-lingual transfer,
AND we can include XNLI `validation`? No — `facebook/xnli` has `train` (392k per lang machine
translated) + `validation` + `test`! Sampling 4,000/lang from `train` across all 15 languages
gives massive 15-language coverage while keeping `test` 100% strictly held out!).
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

XNLI_LANGS = ["ar", "bg", "de", "el", "en", "es", "fr", "hi", "ru", "sw", "th", "tr", "ur", "vi", "zh"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/nli_unified")
    parser.add_argument("--mnli-train", type=int, default=90000)
    parser.add_argument("--xnli-per-lang", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    val_rows = []

    # 1. MNLI (English core)
    print("Loading nyu-mll/multi_nli...", flush=True)
    mnli = load_dataset("nyu-mll/multi_nli")
    mnli_tr = mnli["train"].shuffle(seed=args.seed)
    for i in range(min(args.mnli_train, len(mnli_tr))):
        r = mnli_tr[i]
        if r["label"] in (0, 1, 2):
            train_rows.append({"premise": r["premise"], "hypothesis": r["hypothesis"], "label": int(r["label"]), "lang": "en", "source": "mnli"})
    mnli_val_m = [{"premise": r["premise"], "hypothesis": r["hypothesis"], "label": int(r["label"]), "lang": "en"} for r in mnli["validation_matched"] if r["label"] in (0, 1, 2)]
    mnli_val_mm = [{"premise": r["premise"], "hypothesis": r["hypothesis"], "label": int(r["label"]), "lang": "en"} for r in mnli["validation_mismatched"] if r["label"] in (0, 1, 2)]
    val_rows.extend(mnli_val_m[:1500])
    print(f"  MNLI: train={min(args.mnli_train, len(mnli_tr))}, val_m={len(mnli_val_m)}, val_mm={len(mnli_val_mm)}", flush=True)

    # 2. ANLI (Adversarial hard NLI R1+R2+R3)
    print("Loading facebook/anli...", flush=True)
    anli = load_dataset("facebook/anli")
    anli_test_all = []
    for rd in ["r1", "r2", "r3"]:
        for r in anli[f"train_{rd}"]:
            if r["label"] in (0, 1, 2):
                train_rows.append({"premise": r["premise"], "hypothesis": r["hypothesis"], "label": int(r["label"]), "lang": "en", "source": f"anli_{rd}"})
        for r in anli[f"dev_{rd}"]:
            if r["label"] in (0, 1, 2):
                val_rows.append({"premise": r["premise"], "hypothesis": r["hypothesis"], "label": int(r["label"]), "lang": "en"})
        for r in anli[f"test_{rd}"]:
            if r["label"] in (0, 1, 2):
                anli_test_all.append({"premise": r["premise"], "hypothesis": r["hypothesis"], "label": int(r["label"]), "round": rd})
    print(f"  ANLI: added R1+R2+R3 train, held-out test={len(anli_test_all)}", flush=True)

    # 3. WANLI (Challenging reasoning NLI)
    wanli_test = []
    try:
        print("Loading alisawuffles/WANLI...", flush=True)
        wl = load_dataset("alisawuffles/WANLI")
        lbl_map = {"entailment": 0, "neutral": 1, "contradiction": 2}
        wl_tr = wl["train"].shuffle(seed=args.seed)
        n_wl = 0
        for i in range(min(45000, len(wl_tr))):
            r = wl_tr[i]
            l = lbl_map.get(str(r["gold"]).lower())
            if l is not None:
                train_rows.append({"premise": r["premise"], "hypothesis": r["hypothesis"], "label": l, "lang": "en", "source": "wanli"})
                n_wl += 1
        for r in wl["test"]:
            l = lbl_map.get(str(r["gold"]).lower())
            if l is not None:
                wanli_test.append({"premise": r["premise"], "hypothesis": r["hypothesis"], "label": l})
        print(f"  WANLI: train={n_wl}, test={len(wanli_test)}", flush=True)
    except Exception as e:
        print(f"  Skipping WANLI: {e}", flush=True)

    # 4. XNLI (15 languages! Sample train per lang; keep official test strictly held out!)
    print("Loading facebook/xnli across 15 languages...", flush=True)
    xnli_test_rows = []
    n_xnli_tr = 0
    for lg in XNLI_LANGS:
        ds = load_dataset("facebook/xnli", lg)
        if lg != "en":
            tr = ds["train"].shuffle(seed=args.seed)
            for i in range(min(args.xnli_per_lang, len(tr))):
                r = tr[i]
                if r["label"] in (0, 1, 2):
                    train_rows.append({"premise": r["premise"], "hypothesis": r["hypothesis"], "label": int(r["label"]), "lang": lg, "source": "xnli_train"})
                    n_xnli_tr += 1
        for r in ds["validation"].select(range(min(150, len(ds["validation"])))):
            if r["label"] in (0, 1, 2):
                val_rows.append({"premise": r["premise"], "hypothesis": r["hypothesis"], "label": int(r["label"]), "lang": lg})
        # Strictly held-out official test split (sample 400 per lang = 6,000 across 15 langs!)
        te = ds["test"].shuffle(seed=args.seed)
        for i in range(min(400, len(te))):
            r = te[i]
            if r["label"] in (0, 1, 2):
                xnli_test_rows.append({"premise": r["premise"], "hypothesis": r["hypothesis"], "label": int(r["label"]), "lang": lg})
    print(f"  XNLI 15-lang: train={n_xnli_tr}, test={len(xnli_test_rows)}", flush=True)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    def write_jsonl(path: Path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "mnli_mismatched_test.jsonl", mnli_val_mm[:3000])
    write_jsonl(out_dir / "anli_test.jsonl", anli_test_all)
    write_jsonl(out_dir / "wanli_test.jsonl", wanli_test[:3000])
    write_jsonl(out_dir / "xnli_15lang_test.jsonl", xnli_test_rows)

    meta = {
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "train_source_dist": dict(Counter(r["source"] for r in train_rows)),
        "train_label_dist": dict(Counter(r["label"] for r in train_rows)),
        "test_sizes": {
            "mnli_mismatched": min(3000, len(mnli_val_mm)),
            "anli_r123": len(anli_test_all),
            "wanli_test": min(3000, len(wanli_test)),
            "xnli_15lang_test": len(xnli_test_rows),
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    DatasetDict({
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(val_rows),
    }).save_to_disk(str(out_dir / "hf_dataset"))
    print("Saved unified Multilingual NLI / Zero-Shot dataset:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
