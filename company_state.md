# Company State — Founding AI Research & Product Log

**Last updated:** 2026-12-26  
**HF Account:** `ibrahima2222`  
**HF Collection:** `https://huggingface.co/collections/ibrahima2222/mmbert-production-guardrails-and-nlp-suite-141m-307m-6b2f384a6960db7e8e4c0a60`  
**GitHub Cookbook:** `https://github.com/ibusnowden/cookbook.git`  
**North-Star Metric:** Legitimate Hugging Face downloads across open, reproducible, Pareto-frontier small models (100M–307M, centered on `mmBERT-small` 141M, `mmBERT-base` 307M, and compact local OCR VLMs).

---

## 1. Shipped Portfolio & Verified Pareto-Frontier Results (19 Models Live on HF)

Every model is **Apache-2.0**, ungated, zero `trust_remote_code`, strictly zero-leakage evaluated head-to-head against top Hugging Face incumbents, and ships with verified production exports (**FP32 + QUInt8 ONNX** for all 18 `mmBERT` models; **Safetensors + Q8_0/F16 GGUF + mmproj + Ollama Modelfile + vLLM Dockerfile + CLI** for OCR).

| # | Model (HF Repo) | Family | Params | Key Held-Out Benchmark Result vs. Top Incumbent | Production Export | Status |
|---:|---|---|---:|---|---|---|
| 1 | `ibrahima2222/mmbert-pii-redaction-small` | PII / PHI / Secrets | 140.7M | **0.9257** macro char F1 (5 sets; 0.7528 22-lang 0-shot clinical) vs `piiranha-v1` (280M, NC) 0.5692 | 268.4 MB QUInt8 ONNX (99.66%) | **Live** |
| 2 | `ibrahima2222/mmbert-pii-redaction-base` | PII / PHI / Secrets | 307.6M | **0.9388** macro char F1 (5 sets; **0.8233** 22-lang 0-shot clinical) vs `piiranha-v1` 0.5692 | 641.2 MB QUInt8 ONNX (99.66%) | **Live** |
| 3 | `ibrahima2222/mmbert-prompt-guard-base` | Prompt Injection Guard (v2) | 307.5M | **0.9253** macro (10 sets; **#1 overall**; 0.9381 NotInject, 1.000 boundary) vs `Horizon-base` 0.9038 | 309.3 MB full QUInt8 ONNX (100%) | **Live** |
| 4 | `ibrahima2222/mmbert-prompt-guard-small` | Prompt Injection Guard | 140.6M | **0.9247** macro (10 sets; **#2 overall**; 1.000 boundary, 1.000 obfuscated) vs `ProtectAI v2` 0.6658 | 142.0 MB full QUInt8 ONNX (100%) | **Live** |
| 5 | `ibrahima2222/mmbert-toxicity-guard-small` | Toxicity & LLM Safety | 140.6M | **0.9355** macro ROC-AUC (**#1 overall**; 0.9668 unseen Jigsaw, 0.9341 15-lang) vs `Horizon-base` 0.8921, `TextDetox 560M` 0.8906 | 268.4 MB QUInt8 ONNX (100%, 54ms) | **Live** |
| 6 | `ibrahima2222/mmbert-toxicity-guard-base` | Toxicity & LLM Safety | 307.5M | **0.9333** macro ROC-AUC / **0.8647** macro F1 (**#1 overall F1**; 0.9704 unseen Jigsaw) | 309.3 MB full QUInt8 ONNX (100%) | **Live** |
| 7 | `ibrahima2222/mmbert-hallucination-guard-small` | RAG Hallucination Guard | 140.6M | **0.9031** macro ROC-AUC (RAGTruth 0.8640, HaluEval 0.9866, XNLI-15 0.8588; 5× faster than Vectara) | 268.4 MB QUInt8 ONNX (100%) | **Live** |
| 8 | `ibrahima2222/mmbert-hallucination-guard-base` | RAG Hallucination Guard | 307.5M | **0.9087** macro ROC-AUC (HaluEval 0.9891, XNLI-15 **0.8844**) vs `Horizon-base` 0.8176, `Vectara` 0.7437 | 641.1 MB QUInt8 ONNX (100%) | **Live** |
| 9 | `ibrahima2222/mmbert-reranker-small` | Long-Ctx Reranker (v2 KL) | 140.6M | **0.6070** zero-shot BEIR (0.4484 NFCorpus beats `BGE-v2-m3` 568M), **0.9132** 13-lang MLDR (+3.2 over Horizon) | 142.0 MB full QUInt8 ONNX (100%) | **Live** |
| 10 | `ibrahima2222/mmbert-reranker-base` | Long-Ctx Reranker (v2 KL) | 307.5M | **0.6025** zero-shot BEIR, **0.9110** 13-lang MLDR (0.9710 FR, 0.9438 ES, 0.9375 AR) | 641.1 MB QUInt8 ONNX (100%) | **Live** |
| 11 | `ibrahima2222/mmbert-zeroshot-nli-base` | Zero-Shot NLI (15-Lang) | 307.5M | **0.6742** macro acc (**#1 WANLI 0.6797**; +2.34 pts over `mDeBERTa-v3-XNLI` 0.6508, +14.23 XNLI over DeBERTa-EN) | 641.1 MB QUInt8 ONNX (100%) | **Live** |
| 12 | `ibrahima2222/mmbert-zeroshot-nli-small` | Zero-Shot NLI (15-Lang) | 140.6M | **0.6580** macro acc (beats 2× larger `mDeBERTa-v3-XNLI` 0.6508; 0.6693 WANLI, 0.4331 ANLI) | 268.4 MB QUInt8 ONNX (100%, 62ms) | **Live** |
| 13 | `ibrahima2222/mmbert-punctuation-truecase-small` | Punctuation + Truecase | 140.7M | **0.8316** all-lang F1, **97.81%** truecase acc vs `oliverguhr` 560M (0.7125 F1, no truecasing) | 268.4 MB QUInt8 ONNX (100%) | **Live** |
| 14 | `ibrahima2222/mmbert-punctuation-truecase-base` | Punctuation + Truecase | 307.5M | **0.8705** EN/DE/FR/IT F1, **97.64%** truecase acc vs `oliverguhr` 560M (0.8100) | 641.1 MB QUInt8 ONNX (100%) | **Live** |
| 15 | `ibrahima2222/mmbert-adverse-drug-event-base` | Pharmacovigilance ADE | 307.5M | **0.9803** ROC-AUC (beats PubMed `BiomedBERT` 0.9792), 0.8833 F1, 0.9075 prec (`ADE-Corpus-v2`) | 641.1 MB QUInt8 ONNX (100%) | **Live** |
| 16 | `ibrahima2222/mmbert-adverse-drug-event-small` | Pharmacovigilance ADE | 140.6M | **0.9775** ROC-AUC, 0.8693 F1, **0.9083** precision | 268.4 MB QUInt8 ONNX (100%) | **Live** |
| 17 | `ibrahima2222/mmbert-ade-extractor-small` | Drug + ADE Extractor | 140.6M | **0.7453** `ADVERSE_EFFECT` F1 (beats `BiomedBERT` 0.7316), 0.7972 entity F1 | 268.4 MB QUInt8 ONNX (99.3%) | **Live** |
| 18 | `ibrahima2222/mmbert-ade-extractor-base` | Drug + ADE Extractor | 307.5M | **0.8456** `DRUG` F1, 0.7685 entity F1 | 641.1 MB QUInt8 ONNX (99.3%) | **Live** |
| 19 | `ibrahima2222/ocr-long-horizon-258m` | 32K Long-Horizon OCR VLM | 257.5M | **0.8196** `olmOCR` Real PDFs (**+6.74** over `granite-docling-258M` 0.7522), **0.4180** 10-script (**2×** baseline 0.2163), **0.4690** post-40p NED (no drift past p40) | **178 MB Q8_0 GGUF + 190 MB mmproj**, Ollama, Docker, vLLM, SGLang | **Live** |

---

## 2. Key Scientific & Engineering Findings

1. **Reranker v1 (Pointwise BCE) → v2 (Listwise KL + Soft-BCE on 1.57M pairs):** Switching from independent pairwise BCE to K=8 listwise softmax KL distillation (`KL(softmax(teacher/T) || softmax(student/T)) + 0.25 * soft_bce`) jumped zero-shot BEIR Macro NDCG@10 by **+4.41 pts** on `mmBERT-small` (`0.5629 → 0.6070`), beating `BAAI/bge-reranker-v2-m3` (568M) on BEIR NFCorpus (`0.4484` vs `0.4425`) while leading `Horizon-small` by **+3.16 pts** on 13-language long-doc MLDR (`0.9132` vs `0.8816`).
2. **ONNX Single-Logit Verification Fix:** Fixed `export_onnx.py` so `num_labels == 1` models verify sigmoid probability parity (`< 0.03`) rather than `argmax` (which trivially passes on 1-logit outputs). This caught quantization drift on rerankers automatically and guaranteed 100.0% sigmoid parity across all exports.
3. **OCR v1 → v2 → v3 Breakthrough (0.1180 → 0.7813 → 0.8196 on Real PDFs):**
   - **Root causes fixed between v1 and v2:** (a) Granite's `pad_token_id == eos_token_id == 100257` masked out EOS in v1, fixed by masking strictly `attention_mask == 0`; (b) Granite defaults to `padding_side="left"`, fixed by setting `padding_side="right"` during training; (c) downsampling A4 pages to 512×512 single-tile made small text illegible, fixed with aspect-preserving `longest_edge=1024` + `do_image_splitting=True` (`192–320` visual tokens/page).
   - **Stage-2 v3 scaling (28,133 examples: 18,547 real PDFs from `olmOCR-mix-1025` + 3,878 multi-page 2–4p sequences + 10 scripts) + anti-loop decoding (`DegenerateLoopStopper` + `rep_penalty=1.03`):** Lifted held-out `olmOCR` accuracy to **0.8196 (+6.74 over stock `granite-docling-258M`)**, doubled 10-script multilingual accuracy (**0.4180 vs 0.2163**), and eliminated post-40-page drift (`0.4690` post-40p NED vs `0.4859` overall).
   - **Honest ~100M OCR Pruning Ablation:** Tested 6 depth-pruning variants (`4V+5T`, `4V+6T`, `SmolVLM 8V+6T`, `SmolVLM 12V+6T`, and KL-distilled `6V+6T` / `12V+8T`); all plateaued at `eval_loss 3.10–4.64` vs unpruned `0.8967`, proving that cutting 75% of a 30-layer VLM decoder requires pretraining-scale corpora to recover. Per our integrity standard, we did **not** publish degraded pruned checkpoints; instead, `ocr-long-horizon-258m` delivers a **178 MB `Q8_0` GGUF** edge footprint with full 30-layer fidelity.
   - **GGUF Conversion Fix for Granite-Docling:** `granite-docling-258M` ships with `text_config.vocab_size=100352` while its tokenizer includes `<end_of_utterance>` at ID `100352`. Padding `vocab_size` to `100416` in a temporary conversion directory enabled clean `llama.cpp` export of `q8_0.gguf` (178.0 MB), `f16.gguf` (331.7 MB), and `mmproj-f16.gguf` (190.0 MB).
4. **Repository & HF Security Audit:** Verified **0 real credentials/tokens** ever existed, scrubbed all internal paths, cluster hostnames, synthetic key placeholders, and `training_args.bin` files across both GitHub (clean squashed history) and all Hugging Face repos.

---

## 3. Next Best Actions

1. **Interactive Hugging Face Spaces Demos:** Launch Gradio demos for the 4-pillar Guardrail Stack (PII + Prompt Injection + Toxicity + Hallucination) and the 32K PDF-to-Markdown OCR VLM to drive organic discovery.
2. **Pretraining-Scale ~100M OCR Research:** To reach 93%+ at true 100M parameters, train a dedicated narrow-vocab (32k BPE) 6-layer vision + 12-layer text encoder-decoder on >500k synthetic + real PDF pages rather than depth-pruning a 30-layer 100k-vocab VLM.
3. **Ecosystem PRs:** Contribute drop-in configs for `llm-guard`, `Presidio`, `transformers.js`, and `vLLM` documentation linking to `ibrahima2222` and `github.com/ibusnowden/cookbook`.
