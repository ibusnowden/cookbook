"""
Train mmBERT-small (140M) or mmBERT-base (307M) for multilingual PII & Clinical PHI
token classification using PyTorch + Hugging Face Trainer on H100 (bf16).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from seqeval.metrics import f1_score, precision_score, recall_score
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


def align_labels_batch(examples, tokenizer, label2id, max_length=1024):
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        padding=False,
    )
    all_labels = []
    for offsets, spans_json in zip(tokenized["offset_mapping"], examples["spans_json"]):
        spans = json.loads(spans_json)
        labels = []
        span_idx = 0
        n_spans = len(spans)
        prev_span_id = -1

        for tok_start, tok_end in offsets:
            if tok_start == tok_end:
                # Special token ([CLS], [SEP], etc.)
                labels.append(-100)
                prev_span_id = -1
                continue

            while span_idx < n_spans and spans[span_idx]["end"] <= tok_start:
                span_idx += 1

            assigned = 0  # O
            matched_id = -1
            if span_idx < n_spans:
                sp = spans[span_idx]
                # Token overlaps with span
                if tok_end > sp["start"] and tok_start < sp["end"]:
                    overlap = min(tok_end, sp["end"]) - max(tok_start, sp["start"])
                    tok_len = max(1, tok_end - tok_start)
                    # Require meaningful overlap (handles leading whitespace tokens cleanly)
                    if overlap >= 1 and (overlap / tok_len >= 0.4 or sp["end"] - sp["start"] <= 2):
                        pfx = "I" if prev_span_id == span_idx else "B"
                        assigned = label2id[f"{pfx}-{sp['label']}"]
                        matched_id = span_idx
            labels.append(assigned)
            prev_span_id = matched_id

        all_labels.append(labels)

    tokenized.pop("offset_mapping")
    tokenized["labels"] = all_labels
    return tokenized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True, help="jhu-clsp/mmBERT-small or jhu-clsp/mmBERT-base")
    parser.add_argument("--data-dir", type=str, default="data/processed/pii_unified")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--eval-steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    meta = json.loads((Path(args.data_dir) / "metadata.json").read_text())
    bio_labels = meta["bio_labels"]
    label2id = {lbl: i for i, lbl in enumerate(bio_labels)}
    id2label = {i: lbl for i, lbl in enumerate(bio_labels)}

    print(f"Loading tokenizer & dataset for {args.base_model} ({len(bio_labels)} BIO labels)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    ds = load_from_disk(str(Path(args.data_dir) / "hf_dataset"))

    print("Tokenizing & aligning BIO labels...", flush=True)
    tokenized_ds = ds.map(
        lambda batch: align_labels_batch(batch, tokenizer, label2id, args.max_length),
        batched=True,
        batch_size=1000,
        num_proc=8,
        remove_columns=ds["train"].column_names,
        desc="Aligning BIO labels",
    )

    config = AutoConfig.from_pretrained(
        args.base_model,
        num_labels=len(bio_labels),
        id2label=id2label,
        label2id=label2id,
    )
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        config=config,
        torch_dtype=torch.bfloat16,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.base_model}: {n_params:,} parameters ({n_params/1e6:.2f}M)", flush=True)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        true_seqs, pred_seqs = [], []
        tp_bin = fp_bin = fn_bin = 0
        for pred_row, lbl_row in zip(preds, labels):
            t_seq, p_seq = [], []
            for p, l in zip(pred_row, lbl_row):
                if l == -100:
                    continue
                t_seq.append(id2label[int(l)])
                p_seq.append(id2label[int(p)])
                if l > 0 and p > 0:
                    tp_bin += 1
                elif l == 0 and p > 0:
                    fp_bin += 1
                elif l > 0 and p == 0:
                    fn_bin += 1
            true_seqs.append(t_seq)
            pred_seqs.append(p_seq)

        ent_p = precision_score(true_seqs, pred_seqs)
        ent_r = recall_score(true_seqs, pred_seqs)
        ent_f1 = f1_score(true_seqs, pred_seqs)
        bin_p = tp_bin / max(1, tp_bin + fp_bin)
        bin_r = tp_bin / max(1, tp_bin + fn_bin)
        bin_f1 = 2 * bin_p * bin_r / max(1e-9, bin_p + bin_r)
        return {
            "entity_precision": round(float(ent_p), 4),
            "entity_recall": round(float(ent_r), 4),
            "entity_f1": round(float(ent_f1), 4),
            "binary_token_precision": round(float(bin_p), 4),
            "binary_token_recall": round(float(bin_r), 4),
            "binary_token_f1": round(float(bin_f1), 4),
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
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        bf16=True,
        tf32=True,
        dataloader_num_workers=4,
        group_by_length=True,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="entity_f1",
        greater_is_better=True,
        logging_steps=100,
        report_to="none",
        seed=args.seed,
    )

    collator = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        processing_class=tokenizer,
        data_collator=collator,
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
