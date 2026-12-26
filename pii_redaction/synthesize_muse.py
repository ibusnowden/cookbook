"""
Generate high-value synthetic multilingual PII, clinical PHI, DevSecOps secret,
and hard-negative (zero-PII) documents using local Muse-Glimmer-1.5 (30B).

Every generated span is programmatically verified for exact substring match
and non-overlapping character offsets before being accepted.
"""
import argparse
import concurrent.futures
import json
import os
import random
import re
import time
from pathlib import Path
from openai import OpenAI

LANGUAGES = [
    ("Chinese", "zh"),
    ("Arabic", "ar"),
    ("Portuguese", "pt"),
    ("Korean", "ko"),
    ("Hindi", "hi"),
    ("Russian", "ru"),
    ("Turkish", "tr"),
    ("Polish", "pl"),
    ("Vietnamese", "vi"),
    ("Indonesian", "id"),
    ("French", "fr"),
    ("German", "de"),
    ("Spanish", "es"),
    ("English", "en"),
]

ALLOWED_LABELS = {
    "PERSON", "EMAIL", "PHONE", "STREET_ADDRESS", "LOCATION", "POSTCODE",
    "DATE_OF_BIRTH", "DATE_TIME", "AGE", "NATIONAL_ID", "CREDIT_CARD",
    "BANK_ACCOUNT", "MEDICAL_ID", "ORGANIZATION", "USERNAME", "PASSWORD",
    "API_KEY", "IP_ADDRESS", "URL", "ACCOUNT_ID", "VEHICLE_ID", "DEVICE_BIOMETRIC_ID",
}

SCENARIOS = [
    # Multilingual everyday / enterprise / financial / clinical
    ("multilingual_general", "Write a realistic {lang} customer support email, HR onboarding record, rental lease, or insurance claim containing realistic synthetic PII (names, phone, email, address, city/country, postcode, date of birth, national ID or account number, company name)."),
    ("multilingual_clinical", "Write a realistic {lang} clinical outpatient letter, discharge summary, or lab report containing realistic synthetic PHI (patient name, doctor name, age, date of birth, medical record number, hospital/clinic organization, address, phone, appointment date) along with realistic medical symptoms/medications (do NOT tag medical conditions or drugs as PII)."),
    ("devsecops_secrets", "Write a realistic {lang} developer bug report, incident Slack thread, CI/CD crash log, or .env configuration snippet containing realistic fake secrets and identifiers: API keys (e.g. sk-live-..., ghp_..., AKIA..., Bearer tokens), passwords, database connection strings, internal IPv4/IPv6 addresses, usernames, emails, URLs, and server hostnames."),
    ("long_document", "Write a detailed, multi-paragraph (250-450 words) realistic {lang} legal, financial, or customer case note with scattered synthetic PII/PHI entities embedded naturally across paragraphs."),
    ("hard_negative", "Write a realistic {lang} technical documentation excerpt, scientific abstract, code snippet with version numbers (like v3.14.2, port 8080, HTTP 404, 192 items), or general encyclopedia paragraph that contains ZERO personal identifiable information, zero real people's contact details, zero credentials, and zero patient/customer identifiers. Return an empty entities list []."),
]

SYSTEM_PROMPT = """You are a synthetic PII/PHI training data generator.
Return ONLY valid JSON with this exact schema:
{"text": "<the document>", "entities": [{"text": "<exact substring from text>", "label": "<LABEL>"}]}

Allowed labels ONLY:
PERSON, EMAIL, PHONE, STREET_ADDRESS, LOCATION, POSTCODE, DATE_OF_BIRTH, DATE_TIME, AGE, NATIONAL_ID, CREDIT_CARD, BANK_ACCOUNT, MEDICAL_ID, ORGANIZATION, USERNAME, PASSWORD, API_KEY, IP_ADDRESS, URL, ACCOUNT_ID, VEHICLE_ID, DEVICE_BIOMETRIC_ID

Rules:
1. Use completely fictional, realistic synthetic data (never real private individuals).
2. Every entity "text" MUST appear verbatim inside "text".
3. Do NOT tag generic words, job titles, medical diagnoses, medications, software libraries, or version numbers.
4. For PERSON, tag the full name together as one span (e.g., "Dr. Elena Morales" -> tag "Elena Morales").
5. Output raw JSON only, no markdown fences or commentary."""


def extract_json(raw: str):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(raw[start:end + 1])
    except Exception:
        return None


def align_spans(text: str, entities: list):
    """Find non-overlapping exact character offsets for every valid entity."""
    if not isinstance(text, str) or len(text.strip()) < 25:
        return None
    spans = []
    occupied = [False] * len(text)
    # Sort longer entity strings first to avoid partial shadowing
    valid_ents = []
    for e in entities or []:
        if not isinstance(e, dict):
            continue
        et = str(e.get("text", "")).strip()
        lbl = str(e.get("label", "")).strip().upper()
        if not et or lbl not in ALLOWED_LABELS:
            continue
        valid_ents.append((et, lbl))

    # Deduplicate (text, label) while preserving order
    seen = set()
    uniq = []
    for et, lbl in sorted(valid_ents, key=lambda x: -len(x[0])):
        if (et, lbl) not in seen:
            seen.add((et, lbl))
            uniq.append((et, lbl))

    for et, lbl in uniq:
        start_idx = 0
        while True:
            pos = text.find(et, start_idx)
            if pos == -1:
                break
            end = pos + len(et)
            if not any(occupied[pos:end]):
                for i in range(pos, end):
                    occupied[i] = True
                spans.append({"start": pos, "end": end, "label": lbl, "text": et})
            start_idx = end

    spans.sort(key=lambda x: x["start"])
    return spans


def generate_one(client: OpenAI, model: str, idx: int, seed: int):
    rng = random.Random(seed + idx)
    # Weighted scenario sampling
    scenario_weights = [0.35, 0.22, 0.18, 0.10, 0.15]
    scen_name, scen_prompt = rng.choices(SCENARIOS, weights=scenario_weights, k=1)[0]
    if scen_name == "devsecops_secrets" and rng.random() < 0.55:
        lang_name, lang_code = ("English", "en")
    else:
        lang_name, lang_code = rng.choice(LANGUAGES)

    user_msg = (
        scen_prompt.format(lang=lang_name)
        + f" Variation seed: {rng.randint(10000, 999999)}. Make the names, numbers, and domain fresh and diverse."
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.85,
            max_tokens=1100,
            timeout=90,
        )
        content = resp.choices[0].message.content or ""
        obj = extract_json(content)
        if not obj or "text" not in obj:
            return None
        text = obj["text"]
        raw_ents = obj.get("entities", [])
        if scen_name == "hard_negative":
            if len(raw_ents) > 0:
                return None
            if len(text.strip()) < 40:
                return None
            return {
                "text": text,
                "spans": [],
                "language": lang_code,
                "source": f"muse_{scen_name}",
            }
        spans = align_spans(text, raw_ents)
        if spans is None or len(spans) == 0:
            return None
        return {
            "text": text,
            "spans": spans,
            "language": lang_code,
            "source": f"muse_{scen_name}",
        }
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="data/processed/pii_muse_synthetic.jsonl")
    parser.add_argument("--n", type=int, default=2500)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-url", type=str, default="http://localhost:8021/v1")
    parser.add_argument("--model", type=str, default="muse-glimmer-1.5")
    args = parser.parse_args()

    api_key = os.environ.get("LOCAL_API_KEY")
    if not api_key:
        raise RuntimeError("LOCAL_API_KEY env var must be set")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=args.base_url, api_key=api_key)

    existing = 0
    if out_path.exists():
        with open(out_path) as f:
            existing = sum(1 for _ in f)
    print(f"Starting synthetic PII generation: target={args.n}, existing={existing}, workers={args.workers}", flush=True)

    t0 = time.time()
    written = existing
    attempts = 0
    batch_idx = existing
    with open(out_path, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            while written < args.n:
                need = min(args.workers * 3, (args.n - written) + args.workers)
                futs = [
                    ex.submit(generate_one, client, args.model, batch_idx + i, args.seed)
                    for i in range(need)
                ]
                batch_idx += need
                attempts += need
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    if res is not None and written < args.n:
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        written += 1
                fout.flush()
                elapsed = time.time() - t0
                rate = (written - existing) / max(elapsed, 1e-6)
                print(f"[{elapsed:6.1f}s] written={written}/{args.n} attempts={attempts} rate={rate:.2f} docs/s", flush=True)

    print(f"Done! Total synthetic PII docs: {written} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
