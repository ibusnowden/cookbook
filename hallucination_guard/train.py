"""
Train mmBERT-small (140M) or mmBERT-base (307M) for Multilingual RAG Hallucination
& Faithfulness Detection (sequence pair: context [SEP] claim -> HALLUCINATED / FAITHFUL).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/hallucination_unified")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    id2label = {0: "HALLUCINATED", 1: "FAITHFUL"}
    label2id = {"HALLUCINATED": 0, "FAITHFUL": 1}

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    ds = load_from_disk(str(Path(args.data_dir) / "hf_dataset"))

    tokenized_ds = ds.map(
        lambda b: tokenizer(
            b["context"],
            b["claim"],
            truncation="only_first",
            max_length=args.max_length,
            padding=False,
        ),
        batched=True,
        batch_size=1000,
        num_proc=8,
        remove_columns=["context", "claim", "source", "lang"],
        desc="Tokenizing hallucination pairs",
    )

    config = AutoConfig.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label=id2label,
        label2id=label2id,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        config=config,
        torch_dtype=torch.bfloat16,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.base_model}: {n_params:,} parameters ({n_params/1e6:.2f}M)", flush=True)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()[:, 1]
        preds = (probs >= 0.5).astype(int)
        # Report both faithfulness accuracy/AUC and hallucination-detection F1 (class 0)
        hall_f1 = f1_score(1 - labels, 1 - preds, zero_division=0)
        return {
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "faithful_f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
            "hallucination_f1": round(float(hall_f1), 4),
            "roc_auc": round(float(roc_auc_score(labels, probs)), 4),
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
        eval_steps=600,
        save_strategy="steps",
        save_steps=600,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc",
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
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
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
