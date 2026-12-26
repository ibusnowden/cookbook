# Company State — Founding AI Research & Product Log

**Last updated:** 2026-12-25  
**HF Account:** `ibrahima2222`  
**GitHub Cookbook:** `https://github.com/ibusnowden/cookbook.git`  
**Workspace:** `.`  
**North-Star Metric:** Legitimate Hugging Face downloads across open, reproducible, Pareto-frontier small models (100M–596M, centered on `mmBERT-small` 141M and `mmBERT-base` 307M).

---

## 1. Infrastructure & Assets Audit

| Resource | Status | Details |
|---|---|---|
| Slurm Cluster (`slurm-gpu`) | Active | `h100-node` (8x H100 80GB, driver 560.35.03 / CUDA 12.6), `rtx6000-nodes` (RTX 6000), `rtx5000-nodes` (RTX 5000); `AssocMaxJobsLimit=6` |
| Python Environment | Verified | `./.venv` (Python 3.12, PyTorch 2.6.0+cu124, `transformers 4.57.6`, `datasets 5.0.1`, `onnx 1.24.0`, `onnxruntime 1.32.0`) |
| Hugging Face Auth | Verified | `ibrahima2222` via `HF_HOME=~/.cache/huggingface` |
| GitHub Repo | Verified | `https://github.com/ibusnowden/cookbook.git` |

---

## 2. Shipped Portfolio & Verified Pareto-Frontier Results (8 Models Live on HF)

Every model is **Apache-2.0**, ungated, zero `trust_remote_code`, 8,192-token native context, strictly zero-leakage evaluated against top Hugging Face incumbents, and ships with verified **FP32 + QUInt8 ONNX** exports (`99.66%–100.0%` agreement vs PyTorch).

| Model (HF Repo) | Base | Params | H100 Train Time | Key Held-Out Eval vs Top Incumbent | ONNX QUInt8 Size / Parity / CPU 128-tok | Status |
|---|---|---:|---:|---|---|---|
| [`ibrahima2222/mmbert-pii-redaction-small`](https://huggingface.co/ibrahima2222/mmbert-pii-redaction-small) | `mmBERT-small` | 140.7M | 20.1 min | **0.9257** macro char F1 (5 sets; 0.7528 22-lang 0-shot clinical) vs `piiranha-v1` 0.5692 | 268.4 MB / 99.66% / 71.0 ms | **Published** |
| [`ibrahima2222/mmbert-pii-redaction-base`](https://huggingface.co/ibrahima2222/mmbert-pii-redaction-base) | `mmBERT-base` | 307.6M | 25.0 min | **0.9388** macro char F1 (5 sets; **0.8233** 22-lang 0-shot clinical) vs `piiranha-v1` 0.5692 | 641.2 MB / 99.66% / 133.3 ms | **Published** |
| [`ibrahima2222/mmbert-prompt-guard-small`](https://huggingface.co/ibrahima2222/mmbert-prompt-guard-small) | `mmBERT-small` | 140.6M | 11.6 min | **0.9242** macro (10 sets; **#1 overall**) vs `Horizon-base` 0.9039, `Wolf Defender` 0.8685, `ProtectAI v2` 0.6656 | 142.0 MB / 100.0% / 59.2 ms | **Published** |
| [`ibrahima2222/mmbert-prompt-guard-base`](https://huggingface.co/ibrahima2222/mmbert-prompt-guard-base) | `mmBERT-base` | 307.5M | 17.4 min | **0.9232** macro (10 sets; **#2 overall**; 0.9936 Tool JSON, 0.8812 unseen SafeGuard) | 641.1 MB / 100.0% / 198.2 ms | **Published** |
| [`ibrahima2222/mmbert-hallucination-guard-small`](https://huggingface.co/ibrahima2222/mmbert-hallucination-guard-small) | `mmBERT-small` | 140.6M | 19.6 min | **0.9031** macro ROC-AUC (RAGTruth 0.8640, HaluEval 0.9866, XNLI-15 0.8588) vs `Horizon-base` 0.8176, `Vectara HHEM` 0.7437 | 268.4 MB / 100.0% / 59.5 ms | **Published** |
| [`ibrahima2222/mmbert-hallucination-guard-base`](https://huggingface.co/ibrahima2222/mmbert-hallucination-guard-base) | `mmBERT-base` | 307.5M | 27.9 min | **0.9087** macro ROC-AUC (HaluEval 0.9891, XNLI-15 **0.8844**) vs `Horizon-base` 0.8176, `Vectara HHEM` 0.7437 | 641.1 MB / 100.0% / 126.8 ms | **Published** |
| [`ibrahima2222/mmbert-punctuation-truecase-small`](https://huggingface.co/ibrahima2222/mmbert-punctuation-truecase-small) | `mmBERT-small` | 140.7M | 8.2 min | **0.8316** all-lang core F1, **97.81%** truecase acc vs `oliverguhr` 560M (0.7125 all-lang, 0.8100 4-lang, no truecasing) | 268.4 MB / 100.0% / 57.9 ms | **Published** |
| [`ibrahima2222/mmbert-punctuation-truecase-base`](https://huggingface.co/ibrahima2222/mmbert-punctuation-truecase-base) | `mmBERT-base` | 307.5M | 9.2 min | **0.8208** all-lang, **0.8705** EN/DE/FR/IT core F1, **97.64%** truecase acc vs `oliverguhr` 560M | 641.1 MB / 100.0% / 128.5 ms | **Published** |

**Total GPU Compute Spent:** ~2.32 H100 GPU-hours across all 8 full 3-epoch training runs + ~0.35 RTX 6000/H100 GPU-hours for all 4 head-to-head benchmark suites (~$6–$8 equivalent cloud compute for 8 frontier models!).

---

## 3. Key Technical Findings & Engineering Decisions

1. **ONNX INT8 Quantization on `ModernBERT`/`mmBERT`:** Standard `QInt8` per-tensor quantization breaks `ModernBERT` GeGLU projections (`max_logit_diff ~ 11`, agreement drops to 50–75%). Switching to `QUInt8` per-channel quantization with automatic parity verification (`>= 98%` agreement required, otherwise high-fidelity `Gather`-only `QUInt8` embedding quantization) delivered **99.66%–100.0% agreement** across all 8 models with 2x–4x size reduction (`142 MB`–`268 MB` for `small`, `641 MB` for `base`).
2. **Audit-Caught Baseline Bug:** During hallucination evaluation, substring matching (`"supported"` inside `"UNSUPPORTED"`) initially inverted `Horizon-Labs/hallucination-guard-base` (`0.1824` instead of `0.8176`). Catching and fixing this before final publication preserved strict scientific integrity — our models still lead by `+8.6` to `+9.1` macro ROC-AUC.
3. **Scaling Behavior (`small` 141M vs `base` 307M):** Across all 4 families, `mmBERT-small` (141M) achieves near-parity or slight wins on in-domain benchmarks at 2.2x smaller size and ~2x faster CPU speed, while `mmBERT-base` (307M) excels on **zero-shot cross-lingual / out-of-distribution transfer** (`+7.05` char F1 on 22-language zero-shot clinical de-ID; `+2.56` ROC-AUC on 15-language XNLI faithfulness; `+5.68` F1 on unseen `SafeGuard` prompt injections). Publishing both sizes gives users an authentic Pareto frontier.

---

## 4. Next Best Actions (Growth & Iteration Roadmap)

1. **Interactive Hugging Face Spaces Demos:** Deploy lightweight Gradio/ZeroGPU Spaces for the PII Redactor, Prompt Injection Firewall, and Punctuation+Truecasing live demos linking directly to the 8 model repos (proven driver of organic HF discovery and downloads).
2. **Targeted v2 Iterations Driven by Error Analysis:**
   - **Prompt Guard v2:** Reduce `NotInject` FPR from `7.7%` (`small`) / `10.6%` (`base`) down to `< 2%` (matching `Horizon-Labs` `2.6%`) while keeping `100%` obfuscated evasion recall and `0.99+` indirect tool-output F1, by adding 10k synthetic benign trigger-word prompts generated with a dedicated local `Qwen` / `Muse` batch job.
   - **Hallucination Guard v2:** Close the remaining `0.864 -> 0.90+` gap on `RAGTruth` by adding span-level synthetic perturbations and `VitaminC`/long-context RAG pairs.
   - **New Domains:** Expand into **Multilingual Reranker** (`Horizon-Labs/multilingual-reranker-small` pulls 87k/mo; `Alibaba-NLP/gte-reranker-modernbert-base` pulls 1.09M/mo!) and **Clinical / Health Event Classification & Forecasting** (open public health / biomedical NER & symptom-triage classifiers).
3. **Ecosystem Integrations & Outreach:** Open PRs / integration snippets for `llm-guard`, Microsoft `Presidio`, and `transformers.js`; publish concise benchmark write-ups linking to the reproducible cookbook (`github.com/ibusnowden/cookbook`) and HF collection.
