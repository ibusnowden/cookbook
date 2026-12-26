"""
Build a high-resolution (longest_edge=1024, aspect-preserving — NO blurry 512px squishing!)
Multilingual + Real-PDF Long-Horizon (32K) Document OCR v2 Dataset combining:
  1. Real PDFs from `allenai/olmOCR-mix-1025` (rendered via pypdfium2 at longest_edge=1024,
     paired with crisp natural_text Markdown; `00_documents_eval` strictly held out!)
  2. 10-Script Multilingual pages from `nvidia/OCR-Synthetic-Multilingual-v2` (CC-BY-4.0:
     Latn, Hans, Hant, Jpan, Hang, Arab, Cyrl, Deva, Grek, Hebr; shard #50 strictly held out!)
  3. Multi-Page One-Shot Stitched Long-Horizon Sequences (2–4 pages per sequence separated by
     `<!-- Page N -->`) so the 32K model maintains rock-solid accuracy past 40+ pages!
"""
import argparse
import io
import json
import os
import random
import tarfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import pypdfium2 as pdfium
from huggingface_hub import hf_hub_download
from PIL import Image

SCRIPT_PLAN = [
    ("Latn", 4, 50),
    ("Hans", 2, 50),
    ("Hant", 1, 50),
    ("Jpan", 2, 50),
    ("Hang", 2, 50),
    ("Arab", 2, 50),
    ("Cyrl", 2, 50),
    ("Deva", 1, 50),
    ("Grek", 1, 50),
    ("Hebr", 1, 50),
]


def resize_aspect(img: Image.Image, longest_edge: int = 1024) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > longest_edge:
        scale = longest_edge / float(max(w, h))
        img = img.resize((max(32, int(round(w * scale))), max(32, int(round(h * scale)))), Image.Resampling.LANCZOS)
    return img


def render_pdf_bytes(pdf_bytes: bytes, longest_edge: int = 1024) -> Image.Image:
    pdf = pdfium.PdfDocument(pdf_bytes)
    page = pdf[0]
    w, h = page.get_size()
    scale = longest_edge / max(w, h, 1.0)
    scale = min(max(scale, 1.0), 3.0)
    pil_img = page.render(scale=scale).to_pil()
    pdf.close()
    return resize_aspect(pil_img, longest_edge=longest_edge)


def extract_olmocr_split(parquet_name: str, tar_names: list, img_dir: Path, max_pages: int, prefix: str, longest_edge: int):
    pq_path = hf_hub_download("allenai/olmOCR-mix-1025", parquet_name, repo_type="dataset")
    tbl = pq.read_table(pq_path, columns=["pdf_relpath", "natural_text", "primary_language", "is_rotation_valid", "id"])
    # Map tarball -> {inner_member_suffix: (text, lang, row_id)}
    by_tar = {}
    for rel, txt, lang, rot_ok, rid in zip(
        tbl["pdf_relpath"].to_pylist(),
        tbl["natural_text"].to_pylist(),
        tbl["primary_language"].to_pylist(),
        tbl["is_rotation_valid"].to_pylist(),
        tbl["id"].to_pylist(),
    ):
        if not rel or not txt or not rot_ok:
            continue
        txt = txt.strip()
        if len(txt) < 60 or len(txt) > 3200:
            continue
        if ":" not in rel:
            continue
        tname, inner = rel.split(":", 1)
        by_tar.setdefault(tname, {})[inner.lstrip("./")] = (txt, str(lang or "en"), str(rid))

    rows = []
    for tname in tar_names:
        if len(rows) >= max_pages:
            break
        lookup = by_tar.get(tname, {})
        if not lookup:
            continue
        print(f"  Extracting olmOCR tarball {tname} ({len(lookup)} indexed docs)...", flush=True)
        tar_local = hf_hub_download("allenai/olmOCR-mix-1025", tname, repo_type="dataset")
        with tarfile.open(tar_local, "r:gz") as tf:
            for m in tf:
                if len(rows) >= max_pages:
                    break
                if not m.isfile():
                    continue
                key = m.name.lstrip("./")
                info = lookup.get(key)
                if not info:
                    continue
                txt, lang, rid = info
                f = tf.extractfile(m)
                if f is None:
                    continue
                try:
                    im = render_pdf_bytes(f.read(), longest_edge=longest_edge)
                    safe_id = rid.replace("/", "_")
                    fpath = img_dir / f"{prefix}_{safe_id}.jpg"
                    im.save(fpath, format="JPEG", quality=93)
                    rows.append({
                        "images": [str(fpath)],
                        "markdown": txt,
                        "script": "RealPDF",
                        "num_pages": 1,
                        "lang": lang,
                        "source": "olmocr_1025",
                    })
                except Exception:
                    continue
    return rows


def extract_nvidia_shard(shard_path: str, img_dir: Path, script: str, max_pages: int, prefix: str, longest_edge: int):
    tar_local = hf_hub_download("nvidia/OCR-Synthetic-Multilingual-v2", shard_path, repo_type="dataset")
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
            blocks = [b.strip() for b in (meta.get("block_text") or []) if isinstance(b, str) and b.strip()]
            if not blocks or len(blocks) > 24:
                continue
            md = "\n\n".join(blocks).strip()
            if len(md) < 40 or len(md) > 2200:
                continue
            im = Image.open(io.BytesIO(i_bytes))
            im_res = resize_aspect(im, longest_edge=longest_edge)
            fpath = img_dir / f"{prefix}_{script}_{key}.jpg"
            im_res.save(fpath, format="JPEG", quality=93)
            out.append({
                "images": [str(fpath)],
                "markdown": md,
                "script": script,
                "num_pages": 1,
                "lang": (meta.get("synthdog_lineage") or {}).get("language", script),
                "source": "nvidia_ocr_v2",
            })
        except Exception:
            continue
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/ocr_v2_hd")
    parser.add_argument("--longest-edge", type=int, default=1024)
    parser.add_argument("--max-olmocr-train", type=int, default=6000)
    parser.add_argument("--max-olmocr-test", type=int, default=200)
    parser.add_argument("--max-per-nvidia-shard", type=int, default=550)
    parser.add_argument("--n-multipage", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    train_single = []
    val_single = []
    test_multilingual = []

    # 1. Real PDFs from allenai/olmOCR-mix-1025
    print("Extracting real PDF pages from allenai/olmOCR-mix-1025...", flush=True)
    olm_eval = extract_olmocr_split(
        "00_documents_eval.parquet",
        ["pdf_tarballs/00_documents_eval_00000.tar.gz"],
        img_dir,
        max_pages=args.max_olmocr_test,
        prefix="olm_te",
        longest_edge=args.longest_edge,
    )
    olm_train_raw = extract_olmocr_split(
        "00_documents_train.parquet",
        [f"pdf_tarballs/00_documents_train_{i:05d}.tar.gz" for i in range(4)],
        img_dir,
        max_pages=args.max_olmocr_train,
        prefix="olm_tr",
        longest_edge=args.longest_edge,
    )
    rng.shuffle(olm_train_raw)
    n_olm_val = min(120, max(30, len(olm_train_raw) // 40))
    val_single.extend(olm_train_raw[:n_olm_val])
    train_single.extend(olm_train_raw[n_olm_val:])
    print(f"  olmOCR-mix-1025: train={len(olm_train_raw)-n_olm_val}, val={n_olm_val}, test={len(olm_eval)}", flush=True)

    # 2. 10-script Multilingual pages from nvidia/OCR-Synthetic-Multilingual-v2
    for script, n_shards, test_idx in SCRIPT_PLAN:
        print(f"Extracting nvidia OCR script={script} ({n_shards} train shards + held-out #{test_idx})...", flush=True)
        te_pages = extract_nvidia_shard(
            f"data/{script}/synthdog-{script}-{test_idx:05d}.tar",
            img_dir, script, max_pages=50, prefix="nv_te", longest_edge=args.longest_edge,
        )
        test_multilingual.extend(te_pages)
        tr_pages = []
        for s_i in range(n_shards):
            tr_pages.extend(extract_nvidia_shard(
                f"data/{script}/synthdog-{script}-{s_i:05d}.tar",
                img_dir, script, max_pages=args.max_per_nvidia_shard, prefix=f"nv_tr{s_i}", longest_edge=args.longest_edge,
            ))
        rng.shuffle(tr_pages)
        n_val = min(30, max(12, len(tr_pages) // 30))
        val_single.extend(tr_pages[:n_val])
        train_single.extend(tr_pages[n_val:])
        print(f"  {script}: train={len(tr_pages)-n_val}, val={n_val}, test={len(te_pages)}", flush=True)

    # 3. Synthesize Multi-Page Long-Horizon One-Shot Sequences (2–4 pages per sample)
    print(f"Synthesizing {args.n_multipage} multi-page long-horizon sequences (2–4 pages/shot)...", flush=True)
    by_script = {}
    for row in train_single:
        by_script.setdefault(row["script"], []).append(row)
    scripts = list(by_script.keys())

    train_multi = []
    for _ in range(args.n_multipage):
        k_pages = rng.choices([2, 3, 4], weights=[0.40, 0.35, 0.25], k=1)[0]
        if rng.random() < 0.75:
            sc = rng.choice(scripts)
            pool = by_script[sc]
            picks = rng.sample(pool, min(k_pages, len(pool)))
        else:
            picks = rng.sample(train_single, k_pages)
        imgs = [p["images"][0] for p in picks]
        full_md = "\n\n".join(f"<!-- Page {i+1} -->\n{p['markdown']}" for i, p in enumerate(picks))
        if len(full_md) > 8500:
            continue
        train_multi.append({
            "images": imgs,
            "markdown": full_md,
            "script": picks[0]["script"] if len({p["script"] for p in picks}) == 1 else "MIXED",
            "num_pages": len(picks),
            "lang": picks[0]["lang"],
            "source": "multipage_stitch",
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
    write_jsonl(out_dir / "test_multilingual.jsonl", test_multilingual)
    write_jsonl(out_dir / "test_olmocr.jsonl", olm_eval)

    meta = {
        "longest_edge": args.longest_edge,
        "train_total": len(train_all),
        "train_single_page": len(train_single),
        "train_multi_page": len(train_multi),
        "val_size": len(val_single),
        "test_multilingual": len(test_multilingual),
        "test_olmocr": len(olm_eval),
        "script_dist_train": dict(Counter(r["script"] for r in train_all)),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("Saved OCR v2 HD dataset:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
