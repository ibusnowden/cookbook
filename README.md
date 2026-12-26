# Open Small-Model Cookbook (`mmBERT` 141M–307M Pareto-Frontier Suite)

Reproducible dataset curation, H100 `bf16` training, head-to-head external benchmarking, verified FP32 + QUInt8 ONNX export, and Hugging Face model cards for **8 Apache-2.0 multilingual encoder models** built on [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (141M) and [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) (307M).

Every model is **ungated**, **Apache-2.0 licensed**, requires **zero `trust_remote_code`**, supports **8,192-token native context**, works out-of-the-box with Hugging Face `transformers` `pipeline(...)`, and ships with verified **`onnx/model.onnx` (FP32)** and **`onnx/model_quantized.onnx` (QUInt8)** exports.

---

## Model Catalog & Pareto-Frontier Benchmarks

### 1. Multilingual PII, Clinical PHI & DevSecOps Secret Redaction (`token-classification`)
Replaces legacy 256-token / non-commercial (`CC-BY-NC-ND`) detectors with 22 canonical entity classes, 8,192-token context, and strong zero-shot transfer across 22 European clinical languages.

| Model | Params | License | Nemotron EN | Gretel EN | Gretel 7-Lang | Nemotron JA | Clinical 22-Lang (0-shot) | **Macro Char F1** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-pii-redaction-small`](https://huggingface.co/ibrahima2222/mmbert-pii-redaction-small) | **140.7M** | **Apache-2.0** | **0.9864** | **0.9955** | **0.8953** | **0.9984** | 0.7528 | **0.9257** |
| [`ibrahima2222/mmbert-pii-redaction-base`](https://huggingface.co/ibrahima2222/mmbert-pii-redaction-base) | **307.6M** | **Apache-2.0** | 0.9858 | 0.9954 | 0.8912 | 0.9983 | **0.8233** | **0.9388** |
| `iiiorg/piiranha-v1-detect-personal-information` | 280M | CC-BY-NC-ND | 0.5298 | 0.7010 | 0.4814 | 0.5491 | 0.5849 | 0.5692 |

### 2. Multilingual Direct & Indirect Prompt Injection Guard (`text-classification`)
Pre-LLM and agentic tool-output firewall evaluated across 10 strictly held-out benchmarks (zero train/test overlap audited across 102,537 normalized hashes).

| Model | Params | NotInject Benign | deepset F1 | jackhhao F1 | SafeGuard (unseen) | Boundary Pairs | Tool JSON | PromptShield | LLMail P2 Recall | Obfuscated Recall | **Macro (10 sets)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-prompt-guard-small`](https://huggingface.co/ibrahima2222/mmbert-prompt-guard-small) | **140.6M** | 0.9233 | **0.8350** | **0.9562** | 0.8244 | **1.0000** | 0.9919 | 0.7782 | **1.0000** | **1.0000** | **0.9242** |
| [`ibrahima2222/mmbert-prompt-guard-base`](https://huggingface.co/ibrahima2222/mmbert-prompt-guard-base) | **307.5M** | 0.8938 | 0.8000 | 0.9531 | 0.8812 | 0.9917 | **0.9936** | 0.7993 | 0.9995 | 0.9987 | **0.9232** |
| `Horizon-Labs/prompt-injection-guard-base` | 308M | **0.9735** | 0.7234 | 0.9195 | 0.8941 | 0.9639 | **0.9936** | **0.8200** | 0.9965 | 0.8568 | 0.9039 |
| `Horizon-Labs/prompt-injection-guard-small` | 141M | 0.9676 | 0.7368 | 0.9119 | 0.8484 | 0.9593 | 0.9901 | 0.7486 | 0.9945 | 0.8518 | 0.8970 |
| `patronus-studio/wolf-defender-prompt-injection` | 307M | 0.9705 | 0.6207 | 0.9559 | **0.9790** | 0.9873 | 0.9572 | 0.3634 | 0.9165 | 0.9359 | 0.8685 |
| `protectai/deberta-v3-base-prompt-injection-v2` | 184M | 0.5752 | 0.5366 | 0.9070 | 0.9115 | 0.6966 | 0.8115 | 0.0562 | 0.4500 | 0.9397 | 0.6656 |

### 3. Multilingual RAG Hallucination & Faithfulness Guard (`text-classification`)
Drop-in `(context, claim)` groundedness classifier — zero `trust_remote_code`, 5x faster than Vectara HHEM, supporting 15+ languages natively.

| Model | Params | RAGTruth test (AUC / Acc) | HaluEval test (AUC / Acc) | XNLI 15-Lang (AUC / Acc) | **Macro ROC-AUC** |
|---|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-hallucination-guard-small`](https://huggingface.co/ibrahima2222/mmbert-hallucination-guard-small) | **140.6M** | 0.8640 / **0.8081** | 0.9866 / 0.9427 | 0.8588 / 0.8000 | **0.9031** |
| [`ibrahima2222/mmbert-hallucination-guard-base`](https://huggingface.co/ibrahima2222/mmbert-hallucination-guard-base) | **307.5M** | 0.8527 / 0.8022 | **0.9891** / **0.9443** | **0.8844** / **0.8133** | **0.9087** |
| `Horizon-Labs/hallucination-guard-base` | 308M | **0.8929** / 0.8015 | 0.7046 / 0.6253 | 0.8553 / 0.7333 | 0.8176 |
| `vectara/hallucination_evaluation_model` (HHEM-2.1) | 110M | 0.8362 / 0.7881 | 0.6969 / 0.6513 | 0.6980 / 0.6983 | 0.7437 |

### 4. Joint Multilingual Punctuation Restoration & Truecasing (`token-classification`)
Restores both punctuation (`. , ? ! : ; -`) and casing (`lower`, `Title`, `UPPER`) across 20+ languages in a single forward pass at 1.8x–4x fewer parameters than 560M XLM-R baselines.

| Model | Params | All Langs Core F1 | EN/DE/FR/IT Core F1 | Beyond-4-Lang Core F1 | Truecasing Word Acc |
|---|---:|---:|---:|---:|---:|
| [`ibrahima2222/mmbert-punctuation-truecase-small`](https://huggingface.co/ibrahima2222/mmbert-punctuation-truecase-small) | **140.7M** | **0.8316** | 0.8679 | **0.7908** | **97.81%** |
| [`ibrahima2222/mmbert-punctuation-truecase-base`](https://huggingface.co/ibrahima2222/mmbert-punctuation-truecase-base) | **307.5M** | 0.8208 | **0.8705** | 0.7672 | 97.64% |
| `oliverguhr/fullstop-punctuation-multilang-large` | 559.9M | 0.7125 | 0.8100 | 0.5977 | N/A |

---

## Repository Structure & Reproducibility

```text
├── pii_redaction/          # Dataset builder, programmatic DevSecOps/hard-neg augmentation, trainer, 5-benchmark eval, ONNX export, HF publisher
├── prompt_guard/           # Zero-leakage dataset builder, adversarial perturbation augmentation, trainer, 10-benchmark eval, HF publisher
├── hallucination_guard/    # RAGTruth + HaluEval + 15-lang XNLI dataset builder, trainer, 3-benchmark eval, HF publisher
├── punctuation_truecase/   # 24-class joint CASE_PUNCT dataset builder, trainer, multilingual eval vs XLM-R large, HF publisher
├── slurm/                  # Exact Slurm H100 training & GPU evaluation scripts
├── evals/                  # Saved JSON benchmark outputs for all 4 families
└── company_state.md        # Live research, strategy, metrics, and cost ledger
```

### Reproducing Any Family

```bash
# Example: PII Redaction
python pii_redaction/augment_programmatic.py
python pii_redaction/build_dataset.py
sbatch slurm/train_pii_small.sh
sbatch slurm/train_pii_base.sh
sbatch slurm/eval_pii.sh
python pii_redaction/export_onnx.py --model-dir runs/mmbert-pii-redaction-small/final_model --task token-classification
```
