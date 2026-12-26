"""
Train mmBERT-small (141M) or mmBERT-base (307M) for Drug & Adverse-Event (ADE)
Span Extraction (BIO token classification on public ADE-Corpus-v2, public open-access data).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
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


def align_labels(examples, tokenizer, label2id, max_length=512):
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        padding=False,
    )
    all_labels = []
    for offsets, sp_json in zip(tokenized["offset_mapping"], examples["spans_json"]):
        spans = json.loads(sp_json)
        labels = []
        s_idx = 0
        prev_sid = -1
        for ts, te in offsets:
            if ts == te:
                labels.append(-100)
                prev_sid = -1
                continue
            while s_idx < len(spans) and spans[s_idx]["end"] <= ts:
                s_idx += 1
            assigned = 0
            matched = -1
            if s_idx < len(spans):
                sp = spans[s_idx]
                if te > sp["start"] and ts < sp["end"]:
                    ov = min(te, sp["end"]) - max(ts, sp["start"])
                    if ov >= 1 and (ov / max(1, te - ts) >= 0.4 or sp["end"] - sp["start"] <= 2):
                        pfx = "I" if prev_sid == s_idx else "B"
                        assigned = label2id[f"{pfx}-{sp['label']}"]
                        matched = s_idx
            labels.append(assigned)
            prev_sid = matched
        all_labels.append(labels)
    tokenized.pop("offset_mapping")
    tokenized["labels"] = all_labels
    return tokenized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/ade_ner_unified")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=6.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    meta = json.loads((Path(args.data_dir) / "metadata.json").read_text())
    bio_labels = meta["bio_labels"]
    label2id = {l: i for i, l in enumerate(bio_labels)}
    id2label = {i: l for i, l in enumerate(bio_labels)}

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    ds = load_from_disk(str(Path(args.data_dir) / "hf_dataset"))
    tokenized_ds = ds.map(
        lambda b: align_labels(b, tokenizer, label2id, args.max_length),
        batched=True,
        num_proc=4,
        remove_columns=ds["train"].column_names,
    )

    config = AutoConfig.from_pretrained(args.base_model, num_labels=len(bio_labels), id2label=id2label, label2id=label2id)
    model = AutoModelForTokenClassification.from_pretrained(args.base_model, config=config, torch_dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.base_model}: {n_params:,} params ({n_params/1e6:.2f}M)", flush=True)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        t_seqs, p_seqs = [], []
        for pr, lr in zip(preds, labels):
            ts, ps = [], []
            for p, l in zip(pr, lr):
                if l == -100:
                    continue
                ts.append(id2label[int(l)])
                ps.append(id2label[int(p)])
            t_seqs.append(ts)
            p_seqs.append(ps)
        rep = classification_report(t_seqs, p_seqs, output_dict=True, zero_division=0)
        return {
            "entity_precision": round(float(precision_score(t_seqs, p_seqs)), 4),
            "entity_recall": round(float(recall_score(t_seqs, p_seqs)), 4),
            "entity_f1": round(float(f1_score(t_seqs, p_seqs)), 4),
            "drug_f1": round(float(rep.get("DRUG", {}).get("f1-score", 0.0)), 4),
            "adverse_effect_f1": round(float(rep.get("ADVERSE_EFFECT", {}).get("f1-score", 0.0)), 4),
        }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(out_dir / "ckpts"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=True,
        tf32=True,
        dataloader_num_workers=4,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="entity_f1",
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
    trainer.train()
    val_metrics = trainer.evaluate(tokenized_ds["validation"])
    test_metrics = trainer.evaluate(tokenized_ds["test"], metric_key_prefix="test")

    final_dir = out_dir / "final_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "base_model": args.base_model,
        "num_parameters": n_params,
        "train_samples": len(tokenized_ds["train"]),
        "val_samples": len(tokenized_ds["validation"]),
        "test_samples": len(tokenized_ds["test"]),
        "epochs": args.epochs,
        "lr": args.lr,
        "elapsed_seconds": round(time.time() - t0, 1),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print("TRAINING COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
