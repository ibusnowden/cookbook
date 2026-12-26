"""
Build Stage-2 OCR v3 Real-PDF + Long-Horizon Expansion Dataset:
Appends +10,000 additional crisp real PDF pages from `allenai/olmOCR-mix-1025`
(`00_documents_train_00004..00008.tar.gz`) + 3,500 multi-page 2–4 page real-PDF &
multilingual stitched sequences onto our existing `ocr_v2_hd` images (reusing all
already-extracted images cleanly, zero duplicate downloads!).
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ocr_long_horizon.build_dataset_v2 import extract_olmocr_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-dir", type=str, default="data/processed/ocr_v2_hd")
    parser.add_argument("--out-dir", type=str, default="data/processed/ocr_v3_realpdf")
    parser.add_argument("--extra-olmocr", type=int, default=10000)
    parser.add_argument("--n-multipage", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=103)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    v2_dir = Path(args.v2_dir)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Load existing v2 single-page train & val
    v2_single = []
    with open(v2_dir / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("num_pages", 1) == 1:
                v2_single.append(r)
    with open(v2_dir / "val.jsonl", encoding="utf-8") as f:
        val_rows = [json.loads(l) for l in f if l.strip()]

    print(f"Loaded {len(v2_single):,} existing v2 single-page samples + {len(val_rows)} val.", flush=True)

    # Extract +10,000 fresh real PDFs from olmOCR tarballs 00004..00008
    extra_olm = extract_olmocr_split(
        "00_documents_train.parquet",
        [f"pdf_tarballs/00_documents_train_{i:05d}.tar.gz" for i in range(4, 9)],
        img_dir,
        max_pages=args.extra_olmocr,
        prefix="olm_v3",
        longest_edge=1024,
    )
    print(f"Extracted {len(extra_olm):,} additional real PDF pages from olmOCR-mix-1025!", flush=True)

    all_single = v2_single + extra_olm
    by_script = {}
    for r in all_single:
        by_script.setdefault(r["script"], []).append(r)
    real_pool = by_script.get("RealPDF", all_single)
    scripts = list(by_script.keys())

    # Synthesize 4,000 multi-page (2–4p) sequences, 65% real multi-page PDFs + 35% multilingual!
    multi_rows = []
    for _ in range(args.n_multipage):
        k_pages = rng.choices([2, 3, 4], weights=[0.35, 0.35, 0.30], k=1)[0]
        if rng.random() < 0.65 and len(real_pool) >= k_pages:
            picks = rng.sample(real_pool, k_pages)
        else:
            sc = rng.choice(scripts)
            pool = by_script[sc]
            picks = rng.sample(pool, min(k_pages, len(pool)))
        imgs = [p["images"][0] for p in picks]
        full_md = "\n\n".join(f"<!-- Page {i+1} -->\n{p['markdown']}" for i, p in enumerate(picks))
        if len(full_md) > 8500:
            continue
        multi_rows.append({
            "images": imgs,
            "markdown": full_md,
            "script": picks[0]["script"],
            "num_pages": len(picks),
            "lang": picks[0]["lang"],
            "source": "multipage_stitch_v3",
        })

    train_all = all_single + multi_rows
    rng.shuffle(train_all)

    def write_jsonl(path: Path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train.jsonl", train_all)
    write_jsonl(out_dir / "val.jsonl", val_rows)
    # Copy test pointers cleanly
    for fname in ("test_multilingual.jsonl", "test_olmocr.jsonl"):
        (out_dir / fname).write_text((v2_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")

    meta = {
        "train_total": len(train_all),
        "train_single_page": len(all_single),
        "train_multi_page": len(multi_rows),
        "val_size": len(val_rows),
        "script_dist_train": dict(Counter(r["script"] for r in train_all)),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Saved OCR v3 expansion dataset:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
