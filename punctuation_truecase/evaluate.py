"""
Head-to-head evaluation for Multilingual Punctuation Restoration & Truecasing.

Compares our mmBERT-small (141M) and mmBERT-base (307M) models against
`oliverguhr/fullstop-punctuation-multilang-large` (560M XLM-R, 549k dl/mo!)
on our strictly held-out OASST2-val + Aya-test multilingual benchmark:
  - Punctuation F1 (PERIOD, COMMA, QUESTION, micro & macro) on EN/DE/FR/IT (oliverguhr's 4 languages)
  - Punctuation F1 across ALL 20+ languages
  - Truecasing accuracy & capitalized-word F1 (ours only, since oliverguhr does not restore casing!)
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForTokenClassification, AutoTokenizer

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

OLIVER_MAP = {
    ".": "PERIOD",
    ",": "COMMA",
    "?": "QUESTION",
    "-": "DASH",
    ":": "COLON",
    "0": "O",
}


def eval_ours(model, tokenizer, words_list, gold_labels_list, batch_size=64, device="cuda"):
    id2label = model.config.id2label
    pred_labels_all = []
    t0 = time.time()
    for i in range(0, len(words_list), batch_size):
        bw = words_list[i : i + batch_size]
        enc = tokenizer(bw, is_split_into_words=True, truncation=True, max_length=512, padding=True, return_tensors="pt")
        word_ids_batch = [enc.word_ids(batch_index=j) for j in range(len(bw))]
        inp = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(**inp).logits
        preds = logits.argmax(dim=-1).cpu().tolist()
        for j, (w_ids, p_row) in enumerate(zip(word_ids_batch, preds)):
            n_words = len(bw[j])
            w_preds = ["L_O"] * n_words
            seen_w = set()
            for tok_i, wid in enumerate(w_ids):
                if wid is None or wid in seen_w or wid >= n_words:
                    continue
                seen_w.add(wid)
                w_preds[wid] = id2label[int(p_row[tok_i])]
            pred_labels_all.append(w_preds)
    return pred_labels_all, time.time() - t0


def eval_oliverguhr(model, tokenizer, words_list, batch_size=32, device="cuda"):
    id2label = model.config.id2label
    pred_punct_all = []
    t0 = time.time()
    for i in range(0, len(words_list), batch_size):
        bw = words_list[i : i + batch_size]
        enc = tokenizer(bw, is_split_into_words=True, truncation=True, max_length=512, padding=True, return_tensors="pt")
        word_ids_batch = [enc.word_ids(batch_index=j) for j in range(len(bw))]
        inp = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(**inp).logits
        preds = logits.argmax(dim=-1).cpu().tolist()
        for j, (w_ids, p_row) in enumerate(zip(word_ids_batch, preds)):
            n_words = len(bw[j])
            # oliverguhr predicts punctuation on the LAST subword of each word
            w_preds = ["O"] * n_words
            for tok_i, wid in enumerate(w_ids):
                if wid is None or wid >= n_words:
                    continue
                raw = str(id2label[int(p_row[tok_i])])
                w_preds[wid] = OLIVER_MAP.get(raw, "O")
            pred_punct_all.append(w_preds)
    return pred_punct_all, time.time() - t0


def compute_subset_metrics(gold_labels_list, pred_punct_list, pred_case_list=None):
    g_punct = [lbl.split("_", 1)[1] for seq in gold_labels_list for lbl in seq]
    p_punct = [p for seq in pred_punct_list for p in seq]
    core = ["PERIOD", "COMMA", "QUESTION"]
    res = {
        "period_f1": round(float(f1_score(g_punct, p_punct, labels=["PERIOD"], average="micro", zero_division=0)), 4),
        "comma_f1": round(float(f1_score(g_punct, p_punct, labels=["COMMA"], average="micro", zero_division=0)), 4),
        "question_f1": round(float(f1_score(g_punct, p_punct, labels=["QUESTION"], average="micro", zero_division=0)), 4),
        "core_punct_macro_f1": round(float(f1_score(g_punct, p_punct, labels=core, average="macro", zero_division=0)), 4),
        "all_punct_micro_f1": round(float(f1_score(g_punct, p_punct, labels=["PERIOD", "COMMA", "QUESTION", "EXCLAM", "COLON", "SEMICOLON", "DASH"], average="micro", zero_division=0)), 4),
    }
    if pred_case_list is not None:
        g_case = [lbl.split("_", 1)[0] for seq in gold_labels_list for lbl in seq]
        p_case = [c for seq in pred_case_list for c in seq]
        res["case_acc"] = round(float(accuracy_score(g_case, p_case)), 4)
        res["case_cap_f1"] = round(float(f1_score(g_case, p_case, labels=["C", "U"], average="micro", zero_division=0)), 4)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/punct_unified")
    parser.add_argument("--out", type=str, default="evals/punct_eval_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_ds = load_from_disk(str(Path(args.data_dir) / "hf_dataset"))["test"]
    words_list = list(test_ds["words"])
    labels_list = list(test_ds["labels"])
    langs = list(test_ds["lang"])

    four_langs = {"en", "de", "fr", "it", "eng", "deu", "fra", "ita"}
    idx_4lang = [i for i, lg in enumerate(langs) if lg in four_langs]
    idx_other = [i for i, lg in enumerate(langs) if lg not in four_langs]

    results = {}
    for spec in args.models:
        name, model_path = spec.split("=", 1)
        print("=" * 80, flush=True)
        print(f"Evaluating: {name} ({model_path})", flush=True)
        is_oliver = "oliverguhr" in model_path.lower()
        tokenizer = AutoTokenizer.from_pretrained(model_path, add_prefix_space=True)
        model = AutoModelForTokenClassification.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        ).to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())

        if is_oliver:
            pred_punct, elapsed = eval_oliverguhr(model, tokenizer, words_list, device=device)
            pred_case = None
        else:
            pred_joint, elapsed = eval_ours(model, tokenizer, words_list, labels_list, device=device)
            pred_punct = [[x.split("_", 1)[1] for x in seq] for seq in pred_joint]
            pred_case = [[x.split("_", 1)[0] for x in seq] for seq in pred_joint]

        m_all = compute_subset_metrics(labels_list, pred_punct, pred_case)
        m_4 = compute_subset_metrics(
            [labels_list[i] for i in idx_4lang],
            [pred_punct[i] for i in idx_4lang],
            [pred_case[i] for i in idx_4lang] if pred_case else None,
        )
        m_other = compute_subset_metrics(
            [labels_list[i] for i in idx_other],
            [pred_punct[i] for i in idx_other],
            [pred_case[i] for i in idx_other] if pred_case else None,
        ) if len(idx_other) > 20 else {}

        results[name] = {
            "model_path": model_path,
            "num_parameters": n_params,
            "docs_per_sec": round(len(words_list) / max(elapsed, 1e-6), 1),
            "all_languages": m_all,
            "en_de_fr_it": m_4,
            "beyond_4_languages": m_other,
        }
        print(f"  ALL ({len(words_list)}): core_macro_F1={m_all['core_punct_macro_f1']} all_micro_F1={m_all['all_punct_micro_f1']} case_acc={m_all.get('case_acc', 'N/A')} | {results[name]['docs_per_sec']} docs/s", flush=True)
        print(f"  EN/DE/FR/IT ({len(idx_4lang)}): core_macro_F1={m_4['core_punct_macro_f1']} (P={m_4['period_f1']} C={m_4['comma_f1']} Q={m_4['question_f1']})", flush=True)
        if m_other:
            print(f"  OTHER LANGS ({len(idx_other)}): core_macro_F1={m_other['core_punct_macro_f1']} all_micro_F1={m_other['all_punct_micro_f1']}", flush=True)

        del model
        torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved punctuation eval results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
