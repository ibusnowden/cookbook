"""
Knowledge-Distilled Compact 32K Long-Horizon Multilingual OCR VLM Training:
Prunes our already-trained high-accuracy `ocr-long-horizon-258m` teacher (NOT raw DocTags!)
and trains the compact student (`6V+6T` = 129.9M or `12V+8T` = 179.6M) with joint
token-level Forward KL Distillation + Ground-Truth Cross-Entropy:

  loss = (1 - alpha) * CE(student, labels)
       + alpha * KL(softmax(teacher / T) || softmax(student / T)) * T^2

Every valid target token receives dense 100,352-way OCR probability supervision from the
258M teacher while staying 100% standard `Idefics3ForConditionalGeneration` (works natively
in Transformers, vLLM, SGLang, Docker, Ollama, llama.cpp!).
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import (
    AutoProcessor,
    Idefics3ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)
from ocr_long_horizon.train_v2 import OCRCollatorV2, OCRDataset, extend_context_to_32k, prune_idefics3

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class DistillOCRTrainer(Trainer):
    def __init__(self, *args, teacher_model=None, kl_alpha: float = 0.65, kl_temp: float = 1.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher = teacher_model
        self.kl_alpha = kl_alpha
        self.kl_temp = kl_temp
        if self.teacher is not None:
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**inputs)
        ce_loss = outputs.loss

        if self.teacher is None or not model.training:
            return (ce_loss, outputs) if return_outputs else ce_loss

        t_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        if next(self.teacher.parameters()).device != labels.device:
            self.teacher.to(labels.device)
        with torch.no_grad():
            t_logits = self.teacher(**t_inputs).logits

        # Causal LM shift: logits[:, :-1] predicts labels[:, 1:]
        s_shift = outputs.logits[:, :-1, :].contiguous()
        t_shift = t_logits[:, :-1, :].contiguous()
        l_shift = labels[:, 1:].contiguous()
        mask = l_shift != -100

        if mask.any():
            s_valid = s_shift[mask].float()
            t_valid = t_shift[mask].float()
            T = self.kl_temp
            kl_loss = F.kl_div(
                F.log_softmax(s_valid / T, dim=-1),
                F.softmax(t_valid / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)
            loss = (1.0 - self.kl_alpha) * ce_loss + self.kl_alpha * kl_loss
        else:
            loss = ce_loss
        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-model", type=str, default="runs/ocr-long-horizon-258m-v2/final_model")
    parser.add_argument("--data-dir", type=str, default="data/processed/ocr_v2_hd")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--vision-layers", type=int, default=6)
    parser.add_argument("--text-layers", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=5120)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--kl-alpha", type=float, default=0.65)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    processor = AutoProcessor.from_pretrained(args.teacher_model)
    processor.tokenizer.padding_side = "right"
    if hasattr(processor, "image_processor"):
        processor.image_processor.do_image_splitting = True
        processor.image_processor.size = {"longest_edge": 1024}
        processor.image_processor.max_image_size = {"longest_edge": 512}

    print(f"Loading 258M OCR teacher from {args.teacher_model}...", flush=True)
    teacher = Idefics3ForConditionalGeneration.from_pretrained(args.teacher_model, torch_dtype=torch.bfloat16)

    print(f"Initializing student ({args.vision_layers}V + {args.text_layers}T) directly from teacher...", flush=True)
    student = Idefics3ForConditionalGeneration.from_pretrained(args.teacher_model, torch_dtype=torch.bfloat16)
    student = prune_idefics3(student, args.vision_layers, args.text_layers)
    student = extend_context_to_32k(student)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"Prepared distilled compact OCR student: {n_params:,} params ({n_params/1e6:.2f}M)", flush=True)

    data_dir = Path(args.data_dir)
    train_ds = OCRDataset(data_dir / "train.jsonl")
    val_ds = OCRDataset(data_dir / "val.jsonl")
    collator = OCRCollatorV2(processor, max_length=args.max_length)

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
        gradient_checkpointing=True,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=25,
        report_to="none",
        seed=args.seed,
    )

    trainer = DistillOCRTrainer(
        model=student,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        teacher_model=teacher,
        kl_alpha=args.kl_alpha,
        kl_temp=args.kl_temp,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    final_dir = out_dir / "final_model"
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))

    summary = {
        "base_model": "ibm-granite/granite-docling-258M",
        "teacher_model": "ibrahima2222/ocr-long-horizon-258m",
        "num_parameters": n_params,
        "vision_layers": args.vision_layers,
        "text_layers": args.text_layers,
        "context_length": 32768,
        "longest_edge": 1024,
        "do_image_splitting": True,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "lr": args.lr,
        "kl_alpha": args.kl_alpha,
        "kl_temp": args.kl_temp,
        "elapsed_seconds": round(time.time() - t0, 1),
        "train_loss": round(float(train_result.training_loss), 4),
        "val_metrics": eval_metrics,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print("DISTILLATION COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
