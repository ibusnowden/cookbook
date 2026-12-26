"""Inspect schemas, splits, label taxonomies, and sample rows of permissive PII datasets."""
import os
import json
from collections import Counter
from datasets import load_dataset

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)

DATASETS = [
    ("nvidia/Nemotron-PII", None),
    ("nvidia/Nemotron-PII-Japan", None),
    ("gretelai/gretel-pii-masking-en-v1", None),
    ("gretelai/synthetic_pii_finance_multilingual", None),
    ("urchade/synthetic-pii-ner-mistral-v1", None),
    ("LukasKunhardt/multilingual-clinical-deid-benchmark", None),
]

for name, cfg in DATASETS:
    print("=" * 80)
    print(f"DATASET: {name}")
    try:
        ds = load_dataset(name, cfg)
        print("Splits:", {k: len(v) for k, v in ds.items()})
        first_split = next(iter(ds.keys()))
        ex = ds[first_split][0]
        print("Columns:", list(ex.keys()))
        for k, v in ex.items():
            s = repr(v)
            if len(s) > 260:
                s = s[:260] + "..."
            print(f"  {k}: {s}")

        # Count entity labels in first 2000 rows
        labels = Counter()
        langs = Counter()
        n_scan = min(2000, len(ds[first_split]))
        for i in range(n_scan):
            row = ds[first_split][i]
            if "language" in row and row["language"]:
                langs[str(row["language"])] += 1
            if "spans" in row:
                sp = row["spans"]
                if isinstance(sp, str):
                    try:
                        sp = eval(sp) if sp.startswith("[") else json.loads(sp)
                    except Exception:
                        sp = []
                if isinstance(sp, list):
                    for s in sp:
                        if isinstance(s, dict):
                            lbl = s.get("label") or s.get("entity_type") or s.get("type")
                            if lbl:
                                labels[lbl] += 1
            if "entities" in row:
                ents = row["entities"]
                if isinstance(ents, str):
                    try:
                        ents = json.loads(ents)
                    except Exception:
                        ents = []
                if isinstance(ents, list):
                    for e in ents:
                        if isinstance(e, dict):
                            lbl = e.get("label") or e.get("entity_type") or e.get("types")
                            if lbl:
                                labels[str(lbl)] += 1
        if langs:
            print("Languages (sample):", langs.most_common(15))
        if labels:
            print(f"Unique labels (first {n_scan}): {len(labels)} ->", labels.most_common(30))
    except Exception as e:
        print(f"ERROR: {e}")
