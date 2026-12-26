# Wave 1 Release Notes & Launch Copy (`mmBERT` 141M–307M Suite)

**Date:** 2026-12-25  
**Hugging Face Collection:** https://huggingface.co/collections/ibrahima2222/mmbert-production-guardrails-and-nlp-suite-141m-307m-6b2f384a6960db7e8e4c0a60  
**Reproducible GitHub Cookbook:** https://github.com/ibusnowden/cookbook  
**State & Strategy Log:** `company_state.md` | `README.md`

---

## Twitter / X Launch Hooks

### Option A — Punchy Single-Tweet Hook (Recommended)
> Most production AI guardrails on Hugging Face are stuck in 2023: 256–512 token limits, English-only, non-commercial licenses, or `trust_remote_code`.
>
> So we trained & open-sourced **8 Apache-2.0 `mmBERT` models (141M–307M)** — 8,192-token context, multilingual, verified FP32 + INT8 ONNX, and Pareto-frontier accuracy across 4 production tasks:
>
> • **PII / Clinical PHI Redaction:** `0.939` char F1 (and `0.823` zero-shot across 22 clinical languages) vs `piiranha-v1` `0.569` — commercial Apache-2.0
> • **Prompt Injection & Agent Guard:** `0.924` macro across 10 benchmarks (#1 overall; `1.00` obfuscated evasion) vs `Horizon` `0.904`, `Wolf Defender` `0.869`, `ProtectAI v2` `0.666`
> • **RAG Hallucination Guard:** `0.909` ROC-AUC across RAGTruth, HaluEval & 15-lang XNLI vs `Vectara HHEM` `0.744` — 5x faster, zero `trust_remote_code`
> • **Joint Punctuation + Truecasing:** `0.832` F1 + `97.8%` casing at **141M** (4x smaller than `oliverguhr` 560M `0.713`, which can't truecase)
>
> All 8 models + ONNX: https://huggingface.co/collections/ibrahima2222/mmbert-production-guardrails-and-nlp-suite-141m-307m-6b2f384a6960db7e8e4c0a60
> Full reproducible cookbook + evals: https://github.com/ibusnowden/cookbook

### Option B — Short / High-Curiosity Hook (For a 4-Tweet Thread)
> **Tweet 1:**
> We spent ~2.3 H100 hours training **8 open Apache-2.0 `mmBERT` models (141M & 307M)** to replace the most-downloaded legacy guardrails on Hugging Face.
>
> Every single one beats its incumbent on strictly held-out benchmarks, supports 8,192-token multilingual inputs, and ships with verified INT8 ONNX (`~60ms` on CPU).
>
> Full numbers, models & reproducible cookbook 🧵👇
>
> **Tweet 2 (PII & Prompt Security):**
> 1/ **PII/PHI Redaction** (`mmbert-pii-redaction-small/base`):
> `iiiorg/piiranha-v1` has 1.1M+ downloads despite being non-commercial (`CC-BY-NC-ND`) and 256-token limited.
> Our Apache-2.0 307M model hits **0.9388** macro char F1 vs **0.5692** — and **0.8233** zero-shot across 22 clinical languages.
>
> 2/ **Prompt Injection & Agent Firewall** (`mmbert-prompt-guard-small/base`):
> **0.9242** macro across 10 held-out benchmarks (141M beats 308M Horizon `0.9039`, Wolf Defender `0.8685`, ProtectAI v2 `0.6656`), with `1.000` recall on obfuscated evasion & `0.994` F1 on JSON tool outputs.
>
> **Tweet 3 (RAG Faithfulness & ASR Post-Processing):**
> 3/ **RAG Hallucination Guard** (`mmbert-hallucination-guard-small/base`):
> **0.9087** macro ROC-AUC across RAGTruth, HaluEval & 15-lang XNLI vs Vectara HHEM `0.7437` and Horizon `0.8176` — **5x faster** than Vectara, zero `trust_remote_code`.
>
> 4/ **Multilingual Punctuation + Truecasing** (`mmbert-punctuation-truecase-small/base`):
> **141M** (4x smaller than 560M `oliverguhr` XLM-R!) beats it **0.8316 vs 0.7125** overall (+5.8 F1 on its own 4 languages, +19.3 F1 beyond) AND restores capitalization at **97.81%** accuracy in one pass.
>
> **Tweet 4 (Links + Technical Tip):**
> Bonus tip for anyone exporting `ModernBERT`/`mmBERT` to ONNX: naive `QInt8` breaks GeGLU projections (`~75%` parity). Per-channel `QUInt8` with parity-checked embedding quantization hits **99.66%–100% agreement** at 2x–4x smaller size.
>
> Collection (8 models): https://huggingface.co/collections/ibrahima2222/mmbert-production-guardrails-and-nlp-suite-141m-307m-6b2f384a6960db7e8e4c0a60
> Reproducible code + eval JSONs: https://github.com/ibusnowden/cookbook

---

## Wave 1 Model Summary Table

| Family | Model (HF) | Params | Held-Out Benchmark Result vs. Top Incumbent | ONNX QUInt8 (Size / Parity / CPU 128-tok) |
|---|---|---:|---|---|
| PII / PHI / Secret Redaction | [`mmbert-pii-redaction-small`](https://huggingface.co/ibrahima2222/mmbert-pii-redaction-small) | 140.7M | 0.9257 macro char F1 across 5 sets (0.7528 22-lang 0-shot clinical) vs `iiiorg/piiranha-v1` (280M, NC) 0.5692 | 268.4 MB / 99.66% / 71.0 ms |
| PII / PHI / Secret Redaction | [`mmbert-pii-redaction-base`](https://huggingface.co/ibrahima2222/mmbert-pii-redaction-base) | 307.6M | 0.9388 macro char F1 across 5 sets (0.8233 22-lang 0-shot clinical) vs `piiranha-v1` 0.5692 | 641.2 MB / 99.66% / 133.3 ms |
| Prompt Injection & Agent Guard | [`mmbert-prompt-guard-small`](https://huggingface.co/ibrahima2222/mmbert-prompt-guard-small) | 140.6M | 0.9242 macro across 10 sets (#1 overall; 1.000 boundary pairs, 1.000 obfuscated evasion) vs `Horizon-base` 0.9039, `Wolf Defender` 0.8685, `ProtectAI v2` 0.6656 | 142.0 MB / 100.0% / 59.2 ms |
| Prompt Injection & Agent Guard | [`mmbert-prompt-guard-base`](https://huggingface.co/ibrahima2222/mmbert-prompt-guard-base) | 307.5M | 0.9232 macro across 10 sets (#2 overall; 0.9936 tool JSON, 0.8812 unseen SafeGuard) | 641.1 MB / 100.0% / 198.2 ms |
| RAG Hallucination Guard | [`mmbert-hallucination-guard-small`](https://huggingface.co/ibrahima2222/mmbert-hallucination-guard-small) | 140.6M | 0.9031 macro ROC-AUC (RAGTruth 0.8640, HaluEval 0.9866, XNLI-15 0.8588; 5x faster than Vectara) vs `Horizon-base` 0.8176, `Vectara HHEM` 0.7437 | 268.4 MB / 100.0% / 59.5 ms |
| RAG Hallucination Guard | [`mmbert-hallucination-guard-base`](https://huggingface.co/ibrahima2222/mmbert-hallucination-guard-base) | 307.5M | 0.9087 macro ROC-AUC (HaluEval 0.9891, XNLI-15 0.8844) vs `Horizon-base` 0.8176, `Vectara HHEM` 0.7437 | 641.1 MB / 100.0% / 126.8 ms |
| Punctuation + Truecasing | [`mmbert-punctuation-truecase-small`](https://huggingface.co/ibrahima2222/mmbert-punctuation-truecase-small) | 140.7M | 0.8316 all-lang core F1, 97.81% truecasing acc vs `oliverguhr` 560M XLM-R (0.7125 all-lang, 0.8100 4-lang, no truecasing) | 268.4 MB / 100.0% / 57.9 ms |
| Punctuation + Truecasing | [`mmbert-punctuation-truecase-base`](https://huggingface.co/ibrahima2222/mmbert-punctuation-truecase-base) | 307.5M | 0.8208 all-lang, 0.8705 EN/DE/FR/IT core F1, 97.64% truecasing acc vs `oliverguhr` 560M | 641.1 MB / 100.0% / 128.5 ms |
