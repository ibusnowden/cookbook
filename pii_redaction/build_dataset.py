"""
Build unified, deduplicated, strictly-split, Apache-2.0/CC-BY-4.0 multilingual
PII & Clinical PHI token-classification dataset with 22 canonical entity types.
"""
import argparse
import ast
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from datasets import Dataset, DatasetDict, load_dataset

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)

ENTITY_TYPES = [
    "PERSON",
    "EMAIL",
    "PHONE",
    "STREET_ADDRESS",
    "LOCATION",
    "POSTCODE",
    "DATE_OF_BIRTH",
    "DATE_TIME",
    "AGE",
    "NATIONAL_ID",
    "CREDIT_CARD",
    "BANK_ACCOUNT",
    "MEDICAL_ID",
    "ORGANIZATION",
    "USERNAME",
    "PASSWORD",
    "API_KEY",
    "IP_ADDRESS",
    "URL",
    "ACCOUNT_ID",
    "VEHICLE_ID",
    "DEVICE_BIOMETRIC_ID",
]

BIO_LABELS = ["O"] + [f"{pfx}-{ent}" for ent in ENTITY_TYPES for pfx in ("B", "I")]
LABEL2ID = {lbl: i for i, lbl in enumerate(BIO_LABELS)}
ID2LABEL = {i: lbl for i, lbl in enumerate(BIO_LABELS)}

# Canonical label map across Nemotron-PII, Nemotron-PII-Japan, Gretel EN, Gretel Multilingual
RAW_TO_CANONICAL = {
    # PERSON
    "first_name": "PERSON",
    "last_name": "PERSON",
    "name": "PERSON",
    "person": "PERSON",
    "givenname": "PERSON",
    "surname": "PERSON",
    # EMAIL
    "email": "EMAIL",
    # PHONE
    "phone_number": "PHONE",
    "fax_number": "PHONE",
    "previous_phone_number": "PHONE",
    # STREET_ADDRESS
    "street_address": "STREET_ADDRESS",
    "address": "STREET_ADDRESS",
    # LOCATION
    "city": "LOCATION",
    "state": "LOCATION",
    "county": "LOCATION",
    "prefecture": "LOCATION",
    "country": "LOCATION",
    "coordinate": "LOCATION",
    "local_latlng": "LOCATION",
    # POSTCODE
    "postcode": "POSTCODE",
    "zipcode": "POSTCODE",
    # DATE_OF_BIRTH
    "date_of_birth": "DATE_OF_BIRTH",
    # DATE_TIME
    "date": "DATE_TIME",
    "time": "DATE_TIME",
    "date_time": "DATE_TIME",
    # AGE
    "age": "AGE",
    # NATIONAL_ID
    "ssn": "NATIONAL_ID",
    "tax_id": "NATIONAL_ID",
    "national_id": "NATIONAL_ID",
    "my_number": "NATIONAL_ID",
    "passport_number": "NATIONAL_ID",
    "driver_license_number": "NATIONAL_ID",
    "certificate_license_number": "NATIONAL_ID",
    # CREDIT_CARD
    "credit_debit_card": "CREDIT_CARD",
    "credit_card_number": "CREDIT_CARD",
    "cvv": "CREDIT_CARD",
    "credit_card_security_code": "CREDIT_CARD",
    # BANK_ACCOUNT
    "account_number": "BANK_ACCOUNT",
    "iban": "BANK_ACCOUNT",
    "bban": "BANK_ACCOUNT",
    "bank_routing_number": "BANK_ACCOUNT",
    "swift_bic": "BANK_ACCOUNT",
    "swift_bic_code": "BANK_ACCOUNT",
    "bank_code": "BANK_ACCOUNT",
    "branch_code": "BANK_ACCOUNT",
    "account_pin": "BANK_ACCOUNT",
    "pin": "BANK_ACCOUNT",
    # MEDICAL_ID
    "medical_record_number": "MEDICAL_ID",
    "health_plan_beneficiary_number": "MEDICAL_ID",
    "health_insurer_number": "MEDICAL_ID",
    "health_insurance_card_symbol_number": "MEDICAL_ID",
    "public_expense_payer_number": "MEDICAL_ID",
    "blood_type": "MEDICAL_ID",
    # ORGANIZATION
    "company_name": "ORGANIZATION",
    "company": "ORGANIZATION",
    "domestic_company_name": "ORGANIZATION",
    "bank_name": "ORGANIZATION",
    "branch_name": "ORGANIZATION",
    "medical_institution_name": "ORGANIZATION",
    "public_body_name": "ORGANIZATION",
    "educational_institution_name": "ORGANIZATION",
    # USERNAME
    "user_name": "USERNAME",
    "username": "USERNAME",
    # PASSWORD
    "password": "PASSWORD",
    # API_KEY
    "api_key": "API_KEY",
    "http_cookie": "API_KEY",
    # IP_ADDRESS
    "ipv4": "IP_ADDRESS",
    "ipv6": "IP_ADDRESS",
    "mac_address": "IP_ADDRESS",
    # URL
    "url": "URL",
    # ACCOUNT_ID
    "customer_id": "ACCOUNT_ID",
    "employee_id": "ACCOUNT_ID",
    "unique_id": "ACCOUNT_ID",
    "unique_identifier": "ACCOUNT_ID",
    # VEHICLE_ID
    "vehicle_identifier": "VEHICLE_ID",
    "license_plate": "VEHICLE_ID",
    # DEVICE_BIOMETRIC_ID
    "device_identifier": "DEVICE_BIOMETRIC_ID",
    "biometric_identifier": "DEVICE_BIOMETRIC_ID",
}

LANG_NORMALIZE = {
    "English": "en",
    "German": "de",
    "Italian": "it",
    "Spanish": "es",
    "Dutch": "nl",
    "France": "fr",
    "French": "fr",
    "Swedish": "sv",
    "Japanese": "ja",
}


def parse_list_field(val):
    if isinstance(val, list):
        return val
    if not isinstance(val, str) or not val.strip():
        return []
    try:
        return json.loads(val)
    except Exception:
        try:
            return ast.literal_eval(val)
        except Exception:
            return []


def clean_and_merge_spans(text: str, raw_spans: list):
    """Map raw spans to canonical labels, resolve overlaps, and merge adjacent PERSON parts."""
    n = len(text)
    mapped = []
    for sp in raw_spans:
        if not isinstance(sp, dict):
            continue
        raw_lbl = str(sp.get("label", "")).strip().lower()
        canon = RAW_TO_CANONICAL.get(raw_lbl)
        if not canon:
            continue
        try:
            s = int(sp["start"])
            e = int(sp["end"])
        except Exception:
            continue
        if s < 0 or e > n or e <= s:
            continue
        # Strip leading/trailing whitespace from span
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e <= s:
            continue
        mapped.append({"start": s, "end": e, "label": canon, "raw": raw_lbl})

    # Sort by start asc, length desc
    mapped.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))

    # Remove overlapping spans (keep longer/earlier)
    non_overlap = []
    last_end = -1
    for sp in mapped:
        if sp["start"] >= last_end:
            non_overlap.append(sp)
            last_end = sp["end"]

    # Merge adjacent PERSON parts (e.g. first_name + " " + last_name, or JP surname+givenname)
    merged = []
    for sp in non_overlap:
        if (
            merged
            and merged[-1]["label"] == "PERSON"
            and sp["label"] == "PERSON"
            and sp["start"] - merged[-1]["end"] <= 2
            and text[merged[-1]["end"]:sp["start"]].strip() == ""
        ):
            merged[-1]["end"] = sp["end"]
        else:
            merged.append({"start": sp["start"], "end": sp["end"], "label": sp["label"]})
    return merged


def align_gretel_en_entities(text: str, raw_entities: list):
    """Align Gretel EN entity dicts (text + types without offsets) to exact char spans."""
    n = len(text)
    occupied = [False] * n
    candidates = []
    for ent in raw_entities:
        if not isinstance(ent, dict):
            continue
        et = str(ent.get("entity", "")).strip()
        types = ent.get("types") or []
        if not et or not types:
            continue
        canon = None
        for t in types:
            c = RAW_TO_CANONICAL.get(str(t).strip().lower())
            if c:
                canon = c
                break
        if canon:
            candidates.append((et, canon))

    # Longest entity strings first
    candidates.sort(key=lambda x: -len(x[0]))
    spans = []
    seen = set()
    for et, canon in candidates:
        if (et, canon) in seen:
            continue
        seen.add((et, canon))
        idx = 0
        while True:
            pos = text.find(et, idx)
            if pos == -1:
                break
            end = pos + len(et)
            if not any(occupied[pos:end]):
                for i in range(pos, end):
                    occupied[i] = True
                spans.append({"start": pos, "end": end, "label": canon})
            idx = end

    spans.sort(key=lambda x: x["start"])
    # Merge adjacent PERSON
    merged = []
    for sp in spans:
        if (
            merged
            and merged[-1]["label"] == "PERSON"
            and sp["label"] == "PERSON"
            and sp["start"] - merged[-1]["end"] <= 2
            and text[merged[-1]["end"]:sp["start"]].strip() == ""
        ):
            merged[-1]["end"] = sp["end"]
        else:
            merged.append(sp)
    return merged


def text_hash(t: str) -> str:
    return hashlib.sha256(t.strip().encode("utf-8")).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/pii_unified")
    parser.add_argument("--muse-file", type=str, default="data/processed/pii_muse_synthetic.jsonl")
    parser.add_argument("--nemotron-en-max", type=int, default=65000)
    parser.add_argument("--nemotron-jp-max", type=int, default=35000)
    parser.add_argument("--gretel-en-max", type=int, default=45000)
    parser.add_argument("--gretel-multi-max", type=int, default=48000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    val_rows = []
    seen_hashes = set()
    test_hashes = set()

    # 1. Collect held-out test text hashes first to guarantee ZERO train/test leakage
    print("Auditing held-out test splits for strict zero-leakage deduplication...", flush=True)
    nem_test = load_dataset("nvidia/Nemotron-PII", split="test")
    for r in nem_test:
        test_hashes.add(text_hash(r["text"]))
    gretel_en_test = load_dataset("gretelai/gretel-pii-masking-en-v1", split="test")
    for r in gretel_en_test:
        test_hashes.add(text_hash(r["text"]))
    gretel_multi_test = load_dataset("gretelai/synthetic_pii_finance_multilingual", split="test")
    for r in gretel_multi_test:
        test_hashes.add(text_hash(r["generated_text"]))
    clin_test = load_dataset("LukasKunhardt/multilingual-clinical-deid-benchmark", split="test")
    for r in clin_test:
        test_hashes.add(text_hash(r["text"]))
    print(f"Collected {len(test_hashes)} unique held-out test hashes.", flush=True)

    def add_record(target_list, text, spans, language, source):
        if not text or len(text.strip()) < 10:
            return False
        h = text_hash(text)
        if h in test_hashes or h in seen_hashes:
            return False
        seen_hashes.add(h)
        target_list.append({
            "text": text,
            "spans_json": json.dumps(spans, ensure_ascii=False),
            "language": language,
            "source": source,
        })
        return True

    # 2. nvidia/Nemotron-PII (train split -> train + small val)
    print("Processing nvidia/Nemotron-PII train...", flush=True)
    nem_train = load_dataset("nvidia/Nemotron-PII", split="train").shuffle(seed=args.seed)
    n_added = 0
    for r in nem_train:
        if n_added >= args.nemotron_en_max + 1500:
            break
        spans = clean_and_merge_spans(r["text"], parse_list_field(r["spans"]))
        dest = val_rows if n_added < 1500 else train_rows
        if add_record(dest, r["text"], spans, "en", "nemotron_pii_en"):
            n_added += 1
    print(f"  Added {n_added} Nemotron-PII EN docs.", flush=True)

    # 3. nvidia/Nemotron-PII-Japan (deterministic hash split: 3k held-out test saved separately, 1.5k val, rest train)
    print("Processing nvidia/Nemotron-PII-Japan...", flush=True)
    nem_jp = load_dataset("nvidia/Nemotron-PII-Japan", split="train").shuffle(seed=args.seed)
    jp_test_rows = []
    n_jp_train = 0
    n_jp_val = 0
    for r in nem_jp:
        spans = clean_and_merge_spans(r["text"], parse_list_field(r["spans"]))
        if len(jp_test_rows) < 3000:
            h = text_hash(r["text"])
            if h not in test_hashes:
                test_hashes.add(h)
                jp_test_rows.append({
                    "text": r["text"],
                    "spans_json": json.dumps(spans, ensure_ascii=False),
                    "language": "ja",
                    "source": "nemotron_pii_ja",
                })
        elif n_jp_val < 1000:
            if add_record(val_rows, r["text"], spans, "ja", "nemotron_pii_ja"):
                n_jp_val += 1
        elif n_jp_train < args.nemotron_jp_max:
            if add_record(train_rows, r["text"], spans, "ja", "nemotron_pii_ja"):
                n_jp_train += 1
        else:
            break
    with open(out_dir / "nemotron_jp_heldout_test.jsonl", "w", encoding="utf-8") as f:
        for row in jp_test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Added {n_jp_train} train, {n_jp_val} val, {len(jp_test_rows)} held-out test JP docs.", flush=True)

    # 4. gretelai/gretel-pii-masking-en-v1 (train + validation)
    print("Processing gretelai/gretel-pii-masking-en-v1...", flush=True)
    gretel_en_tr = load_dataset("gretelai/gretel-pii-masking-en-v1", split="train").shuffle(seed=args.seed)
    n_ge = 0
    for r in gretel_en_tr:
        if n_ge >= args.gretel_en_max:
            break
        spans = align_gretel_en_entities(r["text"], parse_list_field(r["entities"]))
        if add_record(train_rows, r["text"], spans, "en", "gretel_pii_en"):
            n_ge += 1
    gretel_en_va = load_dataset("gretelai/gretel-pii-masking-en-v1", split="validation").shuffle(seed=args.seed)
    n_ge_v = 0
    for r in gretel_en_va:
        if n_ge_v >= 1000:
            break
        spans = align_gretel_en_entities(r["text"], parse_list_field(r["entities"]))
        if add_record(val_rows, r["text"], spans, "en", "gretel_pii_en"):
            n_ge_v += 1
    print(f"  Added {n_ge} train, {n_ge_v} val Gretel EN docs.", flush=True)

    # 5. gretelai/synthetic_pii_finance_multilingual (train split, quality_score >= 70)
    print("Processing gretelai/synthetic_pii_finance_multilingual...", flush=True)
    gm_tr = load_dataset("gretelai/synthetic_pii_finance_multilingual", split="train").shuffle(seed=args.seed)
    n_gm = 0
    n_gm_v = 0
    for r in gm_tr:
        if (r.get("quality_score") or 0) < 70:
            continue
        if n_gm >= args.gretel_multi_max and n_gm_v >= 1500:
            break
        text = r["generated_text"]
        lang = LANG_NORMALIZE.get(str(r.get("language", "English")), "en")
        spans = clean_and_merge_spans(text, parse_list_field(r["pii_spans"]))
        if n_gm_v < 1500:
            if add_record(val_rows, text, spans, lang, "gretel_finance_multi"):
                n_gm_v += 1
        elif n_gm < args.gretel_multi_max:
            if add_record(train_rows, text, spans, lang, "gretel_finance_multi"):
                n_gm += 1
    print(f"  Added {n_gm} train, {n_gm_v} val Gretel Multilingual docs.", flush=True)

    # 6. Programmatic DevSecOps secrets + multilingual hard negatives + optional Muse synthetic
    for extra_path in [
        Path("data/processed/pii_prog_augment.jsonl"),
        Path(args.muse_file),
    ]:
        if extra_path.exists():
            print(f"Processing extra synthetic data from {extra_path}...", flush=True)
            extra_docs = []
            with open(extra_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        extra_docs.append(json.loads(line))
                    except Exception:
                        pass
            rng.shuffle(extra_docs)
            n_val = min(200, len(extra_docs) // 10)
            m_tr, m_va = 0, 0
            for i, doc in enumerate(extra_docs):
                spans = [{"start": s["start"], "end": s["end"], "label": s["label"]} for s in doc.get("spans", [])]
                if i < n_val:
                    if add_record(val_rows, doc["text"], spans, doc.get("language", "en"), doc.get("source", "extra")):
                        m_va += 1
                else:
                    if add_record(train_rows, doc["text"], spans, doc.get("language", "en"), doc.get("source", "extra")):
                        m_tr += 1
            print(f"  Added {m_tr} train, {m_va} val docs from {extra_path.name}.", flush=True)

    # 7. Long-context stitched training documents (600-1024 tokens) so mmBERT generalizes cleanly to long documents
    print("Creating 8,000 long-context stitched training documents...", flush=True)
    base_pool = list(train_rows)
    n_stitched = 0
    for _ in range(8000):
        k = rng.randint(2, 4)
        picks = rng.sample(base_pool, k)
        pieces = []
        merged_spans = []
        offset = 0
        for p in picks:
            t = p["text"]
            sps = json.loads(p["spans_json"])
            for s in sps:
                merged_spans.append({"start": s["start"] + offset, "end": s["end"] + offset, "label": s["label"]})
            pieces.append(t)
            offset += len(t) + 2  # "\n\n"
            if offset > 3600:
                break
        if len(pieces) >= 2:
            stitched_text = "\n\n".join(pieces)
            train_rows.append({
                "text": stitched_text,
                "spans_json": json.dumps(merged_spans, ensure_ascii=False),
                "language": picks[0]["language"],
                "source": "stitched_long_context",
            })
            n_stitched += 1
    print(f"  Added {n_stitched} long-context stitched docs.", flush=True)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Stats summary
    src_counts = Counter(r["source"] for r in train_rows)
    lang_counts = Counter(r["language"] for r in train_rows)
    ent_counts = Counter()
    zero_pii = 0
    for r in train_rows:
        sps = json.loads(r["spans_json"])
        if not sps:
            zero_pii += 1
        for s in sps:
            ent_counts[s["label"]] += 1

    meta = {
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "zero_pii_train_docs": zero_pii,
        "entity_types": ENTITY_TYPES,
        "bio_labels": BIO_LABELS,
        "source_counts": dict(src_counts),
        "language_counts": dict(lang_counts),
        "entity_counts": dict(ent_counts),
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    ds_dict = DatasetDict({
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(val_rows),
    })
    ds_dict.save_to_disk(str(out_dir / "hf_dataset"))
    print("Saved unified PII dataset to", out_dir, flush=True)
    print("Summary:", json.dumps({k: v for k, v in meta.items() if k != "bio_labels"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
