# Open Small-Model Cookbook (`mmBERT` 141M–307M + 32K Long-Horizon OCR)

Reproducible dataset curation, GPU `bf16` training, head-to-head external benchmarking, verified FP32 + QUInt8 ONNX & GGUF exports, and Hugging Face model cards for **19 Apache-2.0 open small models**:
- **18 Multilingual `mmBERT` Encoders (141M–307M)** across **7 production NLP & Guardrails families**
- **1 Long-Horizon 32K Multilingual PDF-to-Markdown OCR VLM (`258M`, `178 MB Q8_0 GGUF`)**

Every model is **ungated**, **Apache-2.0 licensed**, requires **zero `trust_remote_code`**, and ships with verified production runtimes (**FP32 + QUInt8 ONNX** for all 18 `mmBERT` encoders; **Transformers + vLLM + SGLang + Docker + Ollama + `llama.cpp` GGUF + mmproj** for OCR).

- **Hugging Face Collection (All 19 Models):** [mmBERT Production Guardrails & NLP Suite (141M–307M)](https://huggingface.co/collections/ibrahima2222/mmbert-production-guardrails-and-nlp-suite-141m-307m-6b2f384a6960db7e8e4c0a60)

---

## Model Catalog & Verified Head-to-Head Benchmarks

### 1. Multilingual PII, Clinical PHI & DevSecOps Secret Redaction (`token-classification`)
22 canonical entity classes, 8,192-token native context, strong zero-shot transfer across 22 European clinical languages.

| Model | Params | License | Nemotron EN | Gretel EN | Gretel 7-Lang | Nemotron JA | Clinical 22-Lang (0-shot) | **Macro Char F1** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-pii-redaction-small`](https://huggingface.co/ibrahima2222/mmbert-pii-redaction-small) | **140.7M** | **Apache-2.0** | **0.9864** | **0.9955** | **0.8953** | **0.9984** | 0.7528 | **0.9257** |
| [`ibrahima2222/mmbert-pii-redaction-base`](https://huggingface.co/ibrahima2222/mmbert-pii-redaction-base) | **307.6M** | **Apache-2.0** | 0.9858 | 0.9954 | 0.8912 | 0.9983 | **0.8233** | **0.9388** |
| `iiiorg/piiranha-v1-detect-personal-information` | 280M | CC-BY-NC-ND | 0.5298 | 0.7010 | 0.4814 | 0.5491 | 0.5849 | 0.5692 |

### 2. Multilingual Direct & Indirect Prompt Injection Guard (`text-classification`)
Pre-LLM & agentic tool-output firewall audited across 10 strictly held-out benchmarks (zero train/test hash overlap).

| Model | Params | NotInject Benign | deepset F1 | jackhhao F1 | SafeGuard (unseen) | Boundary Pairs | Tool JSON | PromptShield | LLMail P2 | Obfuscated | **Macro (10 sets)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-prompt-guard-base`](https://huggingface.co/ibrahima2222/mmbert-prompt-guard-base) | **307.5M** | 0.9381 | 0.7500 | **0.9670** | 0.8624 | **1.0000** | 0.9919 | 0.8048 | 0.9985 | 0.9987 | **0.9253** |
| [`ibrahima2222/mmbert-prompt-guard-small`](https://huggingface.co/ibrahima2222/mmbert-prompt-guard-small) | **140.6M** | 0.9233 | **0.8350** | 0.9562 | 0.8254 | **1.0000** | 0.9919 | 0.7823 | **1.0000** | **1.0000** | **0.9247** |
| `Horizon-Labs/prompt-injection-guard-base` | 308M | **0.9735** | 0.7234 | 0.9195 | 0.8950 | 0.9639 | **0.9939** | **0.8204** | 0.9965 | 0.8543 | 0.9038 |
| `Horizon-Labs/prompt-injection-guard-small` | 141M | 0.9676 | 0.7368 | 0.9119 | 0.8484 | 0.9593 | 0.9901 | 0.7486 | 0.9945 | 0.8518 | 0.8971 |
| `patronus-studio/wolf-defender-prompt-injection` | 307M | 0.9705 | 0.6207 | 0.9559 | **0.9790** | 0.9873 | 0.9576 | 0.3655 | 0.9165 | 0.9372 | 0.8688 |
| `protectai/deberta-v3-base-prompt-injection-v2` | 184M | 0.5752 | 0.5366 | 0.9070 | 0.9115 | 0.6966 | 0.8115 | 0.0562 | 0.4500 | 0.9397 | 0.6658 |

### 3. Multilingual Toxicity & LLM Content Safety Guard (`text-classification`)
Completes the LLM guardrail stack across social moderation (`CivilComments`), LLM user/assistant safety (`NVIDIA Aegis 2.0`), 15-language `TextDetox`, and 100% unseen `Jigsaw` (21,271 held-out examples total).

| Model | Params | CivilComments AUC | NVIDIA Aegis 2.0 AUC | TextDetox 15-Lang AUC | Jigsaw Unseen AUC | **Macro ROC-AUC** | **Macro F1 @ 0.50** |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-toxicity-guard-small`](https://huggingface.co/ibrahima2222/mmbert-toxicity-guard-small) | **140.6M** | 0.9635 | **0.8776** | 0.9341 | 0.9668 | **0.9355** | 0.8622 |
| [`ibrahima2222/mmbert-toxicity-guard-base`](https://huggingface.co/ibrahima2222/mmbert-toxicity-guard-base) | **307.5M** | 0.9581 | 0.8701 | 0.9344 | 0.9704 | **0.9333** | **0.8647** |
| `Horizon-Labs/multilingual-toxicity-base` | 307.5M | 0.9834 | 0.7425 | 0.8600 | 0.9826 | 0.8921 | 0.5313 |
| `textdetox/xlmr-large-toxicity-classifier-v2` | 560M | 0.9235 | 0.6808 | **0.9926** | 0.9655 | 0.8906 | 0.7753 |
| `unitary/multilingual-toxic-xlm-roberta` | 560M | 0.9754 | 0.6935 | 0.7210 | 0.9905 | 0.8451 | 0.5957 |
| `s-nlp/roberta_toxicity_classifier` (EN) | 125M | **0.9877** | 0.7238 | 0.5910 | 0.9896 | 0.8230 | 0.5581 |
| `unitary/toxic-bert` (EN) | 110M | 0.9444 | 0.7145 | 0.5895 | **0.9964** | 0.8112 | 0.5035 |

### 4. Multilingual RAG Hallucination & Faithfulness Guard (`text-classification`)
Drop-in `(context, claim)` groundedness classifier — 5× faster than Vectara HHEM, supporting 15+ languages natively.

| Model | Params | RAGTruth test (AUC / Acc) | HaluEval test (AUC / Acc) | XNLI 15-Lang (AUC / Acc) | **Macro ROC-AUC** |
|---|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-hallucination-guard-small`](https://huggingface.co/ibrahima2222/mmbert-hallucination-guard-small) | **140.6M** | 0.8640 / **0.8081** | 0.9866 / 0.9427 | 0.8588 / 0.8000 | **0.9031** |
| [`ibrahima2222/mmbert-hallucination-guard-base`](https://huggingface.co/ibrahima2222/mmbert-hallucination-guard-base) | **307.5M** | 0.8527 / 0.8022 | **0.9891** / **0.9443** | **0.8844** / **0.8133** | **0.9087** |
| `Horizon-Labs/hallucination-guard-base` | 308M | **0.8929** / 0.8015 | 0.7046 / 0.6253 | 0.8553 / 0.7333 | 0.8176 |
| `vectara/hallucination_evaluation_model` (HHEM-2.1) | 110M | 0.8362 / 0.7881 | 0.6969 / 0.6513 | 0.6980 / 0.6983 | 0.7437 |

### 5. Multilingual Long-Context Cross-Encoder Rerankers (`text-ranking`)
Listwise KL-distilled (`1.57M` pairs across `196.7k` K=8 groups) 1,024-token rerankers for `sentence-transformers` `CrossEncoder` and `transformers`.

| Model | Params | SciFact NDCG@10 | NFCorpus NDCG@10 | FiQA NDCG@10 | **BEIR Macro NDCG@10** | **MLDR 13-Lang Long-Doc Acc** |
|---|---:|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-reranker-small`](https://huggingface.co/ibrahima2222/mmbert-reranker-small) | **140.6M** | 0.8081 | 0.4484 | 0.5645 | **0.6070** | **0.9132** |
| [`ibrahima2222/mmbert-reranker-base`](https://huggingface.co/ibrahima2222/mmbert-reranker-base) | **307.5M** | 0.8056 | 0.4400 | 0.5619 | 0.6025 | 0.9110 |
| `Horizon-Labs/multilingual-reranker-small` (384-tok) | 140.6M | 0.8348 | **0.4579** | 0.5689 | 0.6206 | 0.8816 |
| `Alibaba-NLP/gte-reranker-modernbert-base` (EN) | 149.6M | **0.8489** | 0.4420 | **0.6366** | **0.6425** | 0.8781 |
| `BAAI/bge-reranker-v2-m3` | 567.8M | 0.8269 | 0.4425 | 0.6140 | 0.6278 | **0.9514** |

### 6. Multilingual Zero-Shot Classification & NLI (`zero-shot-classification`)
Drop-in `pipeline("zero-shot-classification")` (`MNLI` + 15-lang `XNLI` + `ANLI R1–R3` + `WANLI`, 1,024-token context).

| Model | Params | XNLI 15-Lang Acc | MNLI Mismatched | ANLI R1–R3 | WANLI | **Macro Acc (4 sets)** |
|---|---:|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-zeroshot-nli-base`](https://huggingface.co/ibrahima2222/mmbert-zeroshot-nli-base) | **307.5M** | 0.7618 | 0.8317 | 0.4238 | **0.6797** | **0.6742** |
| [`ibrahima2222/mmbert-zeroshot-nli-small`](https://huggingface.co/ibrahima2222/mmbert-zeroshot-nli-small) | **140.6M** | 0.7092 | 0.8203 | 0.4331 | 0.6693 | **0.6580** |
| `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | 279M | 0.8143 | 0.8720 | 0.3125 | 0.6043 | 0.6508 |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (EN) | 184M | 0.6195 | **0.9007** | **0.5781** | 0.6453 | 0.6859 |
| `joeddav/xlm-roberta-large-xnli` | 560M | **0.9910**\* | 0.8713 | 0.3275 | 0.6030 | 0.6982\* |

*\*Note: `joeddav/xlm-roberta-large-xnli` was trained on XNLI test splits (`0.9910`); on unseen ANLI and WANLI our 141M and 307M models beat it by +10.5 and +7.7 pts.*

### 7. Joint Multilingual Punctuation Restoration & Truecasing + Public Pharmacovigilance ADE Suite

| Model | Task | Params | Key Held-Out Result vs. Top Incumbent |
|---|---|---:|---|
| [`ibrahima2222/mmbert-punctuation-truecase-small`](https://huggingface.co/ibrahima2222/mmbert-punctuation-truecase-small) | Joint Punct + Truecase | **140.7M** | **0.8316** all-lang F1, **97.81%** truecase acc vs `oliverguhr` 560M (0.7125 F1, no truecasing) |
| [`ibrahima2222/mmbert-punctuation-truecase-base`](https://huggingface.co/ibrahima2222/mmbert-punctuation-truecase-base) | Joint Punct + Truecase | **307.5M** | **0.8705** EN/DE/FR/IT F1, **97.64%** truecase acc vs `oliverguhr` 560M (0.8100 4-lang) |
| [`ibrahima2222/mmbert-adverse-drug-event-base`](https://huggingface.co/ibrahima2222/mmbert-adverse-drug-event-base) | ADE Classification | **307.5M** | **0.9803** ROC-AUC (beats PubMed `BiomedBERT` 0.9792), 0.8833 F1, 0.9075 prec (`ADE-Corpus-v2`) |
| [`ibrahima2222/mmbert-adverse-drug-event-small`](https://huggingface.co/ibrahima2222/mmbert-adverse-drug-event-small) | ADE Classification | **140.6M** | **0.9775** ROC-AUC, 0.8693 F1, **0.9083** precision (`ADE-Corpus-v2`) |
| [`ibrahima2222/mmbert-ade-extractor-small`](https://huggingface.co/ibrahima2222/mmbert-ade-extractor-small) | Drug + ADE BIO NER | **140.6M** | **0.7453** `ADVERSE_EFFECT` F1 (beats `BiomedBERT` 0.7316), 0.7972 overall entity F1 |
| [`ibrahima2222/mmbert-ade-extractor-base`](https://huggingface.co/ibrahima2222/mmbert-ade-extractor-base) | Drug + ADE BIO NER | **307.5M** | **0.8456** `DRUG` F1, 0.7685 overall entity F1 |

### 8. 32K Long-Horizon Multilingual PDF-to-Markdown OCR VLM (`image-text-to-text`)
Built on standard `Idefics3ForConditionalGeneration` (zero `trust_remote_code`, 32,768-token RoPE context, 10 world scripts, native Markdown output). Ships with verified **`q8_0.gguf` (178.0 MB)**, **`f16.gguf` (331.7 MB)**, **`mmproj-f16.gguf` (190.0 MB)**, **`Modelfile` (Ollama)**, **`Dockerfile` (vLLM 32K)**, and **`parse_pdf.py`**.

| Model | Params | Context | Real PDFs (`olmOCR` 50p) | `OmniDocBench` (40p) | 10-Script Multilingual (50p) | 50-Page / Post-40p NED | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`ibrahima2222/ocr-long-horizon-258m`](https://huggingface.co/ibrahima2222/ocr-long-horizon-258m) | **257.5M** | **32,768** | **0.8196** (+6.74) | 0.4407 | **0.4180** (2× baseline) | **0.4859 / 0.4690** | **0.08 p/s** |
| `ibm-granite/granite-docling-258M` (stock) | 257.5M | 8,192 | 0.7522 | **0.5174** | 0.2163 | — (8K single-page) | 0.03 p/s |
| `HuggingFaceTB/SmolVLM-256M-Instruct` (stock) | 256.5M | 8,192 | 0.2066 | 0.0992 | 0.0569 | 0.8677 / 0.7846 | 0.10 p/s |

---

## Repository Structure

```text
├── pii_redaction/          # 22-class PII/PHI/Secrets dataset, trainer, 5-set eval, ONNX export, HF publisher
├── prompt_guard/           # Zero-leakage direct/indirect injection dataset, trainer, 10-set eval, HF publisher
├── toxicity_guard/         # 15-lang + NVIDIA Aegis 2.0 + CivilComments moderation dataset, trainer, 7-model eval
├── hallucination_guard/    # RAGTruth + HaluEval + 15-lang XNLI dataset, trainer, 3-set eval, HF publisher
├── reranker/               # Listwise KL-distilled 1,024-tok reranker (1.57M pairs), BEIR + 13-lang MLDR eval
├── nli_zeroshot/           # MNLI + 15-lang XNLI + ANLI + WANLI zero-shot classifier, 5-model eval, HF publisher
├── punctuation_truecase/   # 24-class joint CASE_PUNCT multilingual dataset, trainer, eval vs 560M XLM-R
├── health_events/          # Public ADE-Corpus-v2 pharmacovigilance classifier & BIO extractor vs BiomedBERT
├── ocr_long_horizon/       # 32K Multilingual PDF-to-Markdown OCR VLM, GGUF+mmproj exporter, parse_pdf.py CLI
├── slurm/                  # Portable Slurm GPU training & evaluation scripts
├── evals/                  # Saved JSON benchmark outputs for every model family
└── company_state.md        # Live research, ablation findings, metrics, and roadmap ledger
```
