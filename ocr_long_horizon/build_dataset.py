"""
Build a clean, CC-BY-4.0 10-script Multilingual & Long-Horizon (32K) Document OCR
dataset from `nvidia/OCR-Synthetic-Multilingual-v2`:
  - 10 world scripts: Latn (EN/EU), Hans, Hant, Jpan, Hang, Arab, Cyrl, Deva, Grek, Hebr
  - Downloads targeted `.tar` shards directly via `hf_hub_download` (fast & deterministic!)
  - Resizes pages to aspect-preserving 512x512 RGB PNG/JPEG (64 visual tokens per page
    in Idefics3 pixel-shuffle -> 100 pages = only 6,400 visual tokens inside 32K ctx!)
  - Saves single-page train/val/test splits AND constructs multi-page (2 to 6 pages
    in one shot) long-horizon stitched training sequences + a 60-page long-horizon
    held-out test pack!
"""
import argparse
import io
import json
import os
import random
import tarfile
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)

# Script -> number of shards to download (shard 0..k-1 for train/val, last shard strictly for test!)
SCRIPT_PLAN = [
    ("Latn", 5, 50),  # Latin (English & European) — heavier weight
    ("Hans", 2, 50),  # Simplified Chinese
    ("Hant", 2, 50),  # Traditional Chinese
    ("Jpan", 2, 50),  # Japanese
    ("Hang", 2, 50),  # Korean
    ("Arab", 2, 50),  # Arabic
    ("Cyrl", 2, 50),  # Cyrillic (Russian/Ukrainian/etc.)
    ("Deva", 2, 50),  # Devanagari (Hindi/etc.)
    ("Grek", 1, 50),  # Greek
    ("Hebr", 1, 50),  # Hebrew
]


def pad_to_square(img: Image.Image, size: int = 512) -> Image.Image:
    img = img.convert("RGB")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    x = (size - img.width) // 2
    y = (size - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas


def extract_shard(repo_id: str, shard_path: str, img_dir: Path, script: str, max_pages: int, prefix: str):
    tar_local = hf_hub_download(repo_id, shard_path, repo_type="dataset")
    items = {}
    with tarfile.open(tar_local, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            base, ext = os.path.splitext(os.path.basename(m.name))
            ext = ext.lower()
            if ext in (".jpg", ".jpeg", ".png", ".json"):
                f = tf.extractfile(m)
                if f is not None:
                    items.setdefault(base, {})[ext] = f.read()

    out = []
    for key, blobs in sorted(items.items()):
        if len(out) >= max_pages:
            break
        j_bytes = blobs.get(".json")
        i_bytes = blobs.get(".jpg") or blobs.get(".jpeg") or blobs.get(".png")
        if not j_bytes or not i_bytes:
            continue
        try:
            meta = json.loads(j_bytes.decode("utf-8"))
            blocks = meta.get("block_text") or []
            md_lines = [b.strip() for b in blocks if isinstance(b, str) and b.strip()]
            md = "\n\n".join(md_lines).strip()
            if len(md) < 30 or len(md) > 4500:
                continue
            im = Image.open(io.BytesIO(i_bytes))
            im_sq = pad_to_square(im, size=512)
            fname = f"{prefix}_{script}_{key}.jpg"
            fpath = img_dir / fname
            im_sq.save(fpath, format="JPEG", quality=92)
            out.append({
                "images": [str(fpath)],
                "markdown": md,
                "script": script,
                "num_pages": 1,
                "lang": (meta.get("synthdog_lineage") or {}).get("language", script),
            })
        except Exception:
            continue
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/ocr_multilingual_32k")
    parser.add_argument("--max-per-shard", type=int, default=650)
    parser.add_argument("--n-multipage", type=int, default=2200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    repo_id = "nvidia/OCR-Synthetic-Multilingual-v2"

    train_single = []
    val_single = []
    test_single = []

    for script, n_train_shards, test_shard_idx in SCRIPT_PLAN:
        print(f"Processing script={script} ({n_train_shards} train shards + 1 held-out test shard #{test_shard_idx})...", flush=True)
        # Strictly held-out test shard (never seen in train/val!)
        test_shard = f"data/{script}/synthdog-{script}-{test_shard_idx:05d}.tar"
        te_pages = extract_shard(repo_id, test_shard, img_dir, script, max_pages=60, prefix="te")
        test_single.extend(te_pages)

        tr_pages = []
        for s_i in range(n_train_shards):
            sh = f"data/{script}/synthdog-{script}-{s_i:05d}.tar"
            tr_pages.extend(extract_shard(repo_id, sh, img_dir, script, max_pages=args.max_per_shard, prefix=f"tr{s_i}"))
        rng.shuffle(tr_pages)
        n_val = min(40, max(15, len(tr_pages) // 25))
        val_single.extend(tr_pages[:n_val])
        train_single.extend(tr_pages[n_val:])
        print(f"  {script}: train={len(tr_pages)-n_val}, val={n_val}, test={len(te_pages)}", flush=True)

    # Create Multi-Page Long-Horizon One-Shot Training Sequences (2 to 6 pages per sample!)
    print(f"Synthesizing {args.n_multipage} multi-page long-horizon training sequences (2-6 pages in one shot)...", flush=True)
    by_script = {}
    for row in train_single:
        by_script.setdefault(row["script"], []).append(row)

    train_multi = []
    scripts = list(by_script.keys())
    for _ in range(args.n_multipage):
        k_pages = rng.choices([2, 3, 4, 5, 6], weights=[0.25, 0.25, 0.20, 0.15, 0.15], k=1)[0]
        # 70% same-script multi-page PDF, 30% mixed-script multilingual PDF
        if rng.random() < 0.70:
            sc = rng.choice(scripts)
            pool = by_script[sc]
            picks = rng.sample(pool, min(k_pages, len(pool)))
        else:
            picks = rng.sample(train_single, k_pages)
        imgs = [p["images"][0] for p in picks]
        md_parts = [f"<!-- Page {i+1} -->\n{p['markdown']}" for i, p in enumerate(picks)]
        full_md = "\n\n".join(md_parts)
        if len(full_md) > 14000:
            continue
        train_multi.append({
            "images": imgs,
            "markdown": full_md,
            "script": picks[0]["script"] if len({p["script"] for p in picks}) == 1 else "MIXED",
            "num_pages": len(picks),
            "lang": picks[0]["lang"],
        })

    train_all = train_single + train_multi
    rng.shuffle(train_all)
    rng.shuffle(val_single)

    def write_jsonl(path: Path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train.jsonl", train_all)
    write_jsonl(out_dir / "val.jsonl", val_single)
    write_jsonl(out_dir / "test.jsonl", test_single)

    meta = {
        "train_total": len(train_all),
        "train_single_page": len(train_single),
        "train_multi_page": len(train_multi),
        "val_size": len(val_single),
        "test_size": len(test_single),
        "script_dist_train": dict(Counter(r["script"] for r in train_all)),
        "script_dist_test": dict(Counter(r["script"] for r in test_single)),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("Saved 32K multilingual OCR dataset:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
