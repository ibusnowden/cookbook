"""
Train mmBERT-small (141M) or mmBERT-base (307M) for Joint Multilingual
Punctuation Restoration & Truecasing (24 joint CASE_PUNCT token classes).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def tokenize_and_align(examples, tokenizer, label2id, max_length=512):
    tokenized = tokenizer(
        examples["words"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    all_labels = []
    for i, word_labels in enumerate(examples["labels"]):
        word_ids = tokenized.word_ids(batch_index=i)
        lbls = []
        # Attach each word's CASE_PUNCT label to its FIRST subword token (standard word-level alignment)
        prev_wid = None
        for wid in word_ids:
            if wid is None or wid == prev_wid:
                lbls.append(-100)
            else:
                lbls.append(label2id[word_labels[wid]])
            prev_wid = wid
        all_labels.append(lbls)
    tokenized["labels"] = all_labels
    return tokenized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/punct_unified")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    meta = json.loads((Path(args.data_dir) / "metadata.json").read_text())
    labels = meta["labels"]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for i, l in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, add_prefix_space=True)
    ds = load_from_disk(str(Path(args.data_dir) / "hf_dataset"))

    tokenized_ds = ds.map(
        lambda b: tokenize_and_align(b, tokenizer, label2id, args.max_length),
        batched=True,
        batch_size=1000,
        num_proc=8,
        remove_columns=ds["train"].column_names,
        desc="Tokenizing punctuation+truecase",
    )

    config = AutoConfig.from_pretrained(
        args.base_model,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        config=config,
        torch_dtype=torch.bfloat16,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.base_model}: {n_params:,} params ({n_params/1e6:.2f}M)", flush=True)

    # Precompute case & punct projection arrays for clean decomposed metrics
    id_to_case = np.array([lbl.split("_", 1)[0] for lbl in labels])
    id_to_punct = np.array([lbl.split("_", 1)[1] for lbl in labels])
    punct_classes = ["PERIOD", "COMMA", "QUESTION", "EXCLAM", "COLON", "SEMICOLON", "DASH"]

    def compute_metrics(eval_pred):
        logits, gold = eval_pred
        preds = np.argmax(logits, axis=-1)
        mask = gold != -100
        g_flat = gold[mask]
        p_flat = preds[mask]

        joint_acc = float(accuracy_score(g_flat, p_flat))
        g_case, p_case = id_to_case[g_flat], id_to_case[p_flat]
        g_punct, p_punct = id_to_punct[g_flat], id_to_punct[p_flat]

        case_acc = float(accuracy_score(g_case, p_case))
        case_f1 = float(f1_score(g_case, p_case, labels=["C", "U"], average="micro", zero_division=0))
        punct_micro_f1 = float(f1_score(g_punct, p_punct, labels=punct_classes, average="micro", zero_division=0))
        punct_macro_f1 = float(f1_score(g_punct, p_punct, labels=["PERIOD", "COMMA", "QUESTION"], average="macro", zero_division=0))
        return {
            "joint_acc": round(joint_acc, 4),
            "case_acc": round(case_acc, 4),
            "case_cap_f1": round(case_f1, 4),
            "punct_micro_f1": round(punct_micro_f1, 4),
            "punct_core_macro_f1": round(punct_macro_f1, 4),
        }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir / "ckpts"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.06,
        lr_scheduler_type="cosine",
        bf16=True,
        tf32=True,
        dataloader_num_workers=4,
        group_by_length=True,
        eval_strategy="steps",
        eval_steps=800,
        save_strategy="steps",
        save_steps=800,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="punct_micro_f1",
        greater_is_better=True,
        logging_steps=100,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8),
        compute_metrics=compute_metrics,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    final_dir = out_dir / "final_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "base_model": args.base_model,
        "num_parameters": n_params,
        "train_samples": len(tokenized_ds["train"]),
        "val_samples": len(tokenized_ds["validation"]),
        "epochs": args.epochs,
        "lr": args.lr,
        "max_length": args.max_length,
        "elapsed_seconds": round(time.time() - t0, 1),
        "train_loss": round(float(train_result.training_loss), 4),
        "val_metrics": eval_metrics,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print("TRAINING COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
