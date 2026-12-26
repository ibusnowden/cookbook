"""
Train mmBERT-small (141M) or mmBERT-base (307M) Cross-Encoder Reranker v2 using
Joint Listwise KL-Divergence + Calibrated Soft-BCE over K=8 query-candidate groups
at 1,024-token context length!

Loss = KL(softmax(teacher_logits / T) || softmax(student_logits / T)) * T^2
     + 0.25 * BCEWithLogits(student_logits, sigmoid(teacher_logits))
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class ListwiseGroupCollator:
    def __init__(self, tokenizer, max_length: int = 1024):
        self.tok = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        B = len(batch)
        K = len(batch[0]["passages"])
        qs = []
        ps = []
        t_logits = []
        for row in batch:
            q = row["query"]
            for p, tl in zip(row["passages"], row["teacher_logits"]):
                qs.append(q)
                ps.append(p)
                t_logits.append(float(tl))
        enc = self.tok(
            qs,
            ps,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        # Reshape to [B, K, L] so HuggingFace Trainer batch-size accounting matches B groups cleanly!
        L = enc["input_ids"].shape[1]
        enc["input_ids"] = enc["input_ids"].view(B, K, L)
        enc["attention_mask"] = enc["attention_mask"].view(B, K, L)
        enc["labels"] = torch.tensor(t_logits, dtype=torch.float32).view(B, K)
        return enc


class ListwiseKLRerankerTrainer(Trainer):
    def __init__(self, *args, temperature: float = 1.0, bce_weight: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.temperature = temperature
        self.bce_weight = bce_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels").float()  # [B, K] teacher logits
        B, K, L = inputs["input_ids"].shape
        flat_inputs = {
            "input_ids": inputs["input_ids"].view(B * K, L),
            "attention_mask": inputs["attention_mask"].view(B * K, L),
        }
        outputs = model(**flat_inputs)
        s_logits = outputs.logits.view(B, K).float()

        T = self.temperature
        p_teacher = F.softmax(labels / T, dim=-1)
        log_p_student = F.log_softmax(s_logits / T, dim=-1)
        loss_kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (T * T)
        loss_bce = F.binary_cross_entropy_with_logits(s_logits, torch.sigmoid(labels))
        loss = loss_kl + self.bce_weight * loss_bce

        if return_outputs:
            outputs.logits = s_logits
            return loss, outputs
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        labels = inputs.pop("labels").float()
        B, K, L = inputs["input_ids"].shape
        flat_inputs = {
            "input_ids": inputs["input_ids"].view(B * K, L),
            "attention_mask": inputs["attention_mask"].view(B * K, L),
        }
        with torch.no_grad():
            with self.compute_loss_context_manager():
                outputs = model(**flat_inputs)
                s_logits = outputs.logits.view(B, K).float()
                T = self.temperature
                loss_kl = F.kl_div(F.log_softmax(s_logits / T, dim=-1), F.softmax(labels / T, dim=-1), reduction="batchmean") * (T * T)
                loss_bce = F.binary_cross_entropy_with_logits(s_logits, torch.sigmoid(labels))
                loss = (loss_kl + self.bce_weight * loss_bce).detach()
        if prediction_loss_only:
            return (loss, None, None)
        return (loss, s_logits.detach(), labels.detach())


def compute_metrics(eval_pred):
    s_logits, t_logits = eval_pred
    # Top-1 agreement with teacher & NDCG@K over group
    top1_acc = float(np.mean(np.argmax(s_logits, axis=-1) == np.argmax(t_logits, axis=-1)))
    # Pairwise rank agreement inside each group
    pos_idx = np.argmax(t_logits, axis=-1)
    rows = np.arange(len(pos_idx))
    pos_scores = s_logits[rows, pos_idx][:, None]
    # Fraction of other candidates beaten by the true top-1 candidate
    beaten = (pos_scores > s_logits).sum(axis=-1) / max(1, s_logits.shape[1] - 1)
    return {"top1_acc": round(top1_acc, 4), "pairwise_acc": round(float(np.mean(beaten)), 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/processed/reranker_v2_listwise")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=4, help="Query groups per GPU step (x8 pairs)")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--bce-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    ds = load_from_disk(str(Path(args.data_dir) / "hf_dataset"))
    config = AutoConfig.from_pretrained(args.base_model, num_labels=1)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, config=config, torch_dtype=torch.bfloat16
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.base_model} Listwise Reranker v2: {n_params:,} params ({n_params/1e6:.2f}M)", flush=True)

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
        remove_unused_columns=False,
        eval_strategy="steps",
        eval_steps=1500,
        save_strategy="steps",
        save_steps=1500,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="pairwise_acc",
        greater_is_better=True,
        logging_steps=100,
        report_to="none",
        seed=args.seed,
    )

    trainer = ListwiseKLRerankerTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=ListwiseGroupCollator(tokenizer, max_length=args.max_length),
        compute_metrics=compute_metrics,
        temperature=args.temperature,
        bce_weight=args.bce_weight,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    final_dir = out_dir / "final_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "base_model": args.base_model,
        "num_parameters": n_params,
        "train_groups": len(ds["train"]),
        "train_samples": len(ds["train"]) * len(ds["train"][0]["passages"]),
        "val_groups": len(ds["validation"]),
        "epochs": args.epochs,
        "lr": args.lr,
        "max_length": args.max_length,
        "loss": f"listwise_kl(T={args.temperature})+{args.bce_weight}*soft_bce",
        "elapsed_seconds": round(time.time() - t0, 1),
        "train_loss": round(float(train_result.training_loss), 4),
        "val_metrics": eval_metrics,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print("TRAINING COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
