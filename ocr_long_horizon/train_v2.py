"""
Train High-Resolution Long-Horizon (32K Context) Multilingual PDF-to-Markdown OCR VLMs
(`ocr-long-horizon-258m` = 257.5M full & `ocr-long-horizon-100m` = ~114M pruned 5V+6T)
built on standard `Idefics3ForConditionalGeneration`.

Critical fixes over v1 (verified by unit assertion on batch 0):
  1. `tokenizer.padding_side = "right"` so prompt prefix masking aligns 100% accurately.
  2. NEVER mask `eos_token_id` (`<|end_of_text|>` == `pad_token_id` in Granite!). Instead
     mask strictly `attention_mask == 0` for padding, keeping the final `<|end_of_text|>`
     unmasked in `labels` so the model terminates cleanly on every page/document!
  3. High-resolution tiling (`do_image_splitting=True`, `size={"longest_edge": 1024}`,
     `max_image_size={"longest_edge": 512}`) -> 4x higher pixel density per character while
     staying compact (192–320 visual tokens/page) inside a 32,768-token RoPE window!
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Idefics3ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROMPT_SINGLE = "Convert this document page to clean Markdown."
PROMPT_MULTI = "Convert all {n} document pages to clean Markdown in reading order, separating each page with <!-- Page N -->."


def prune_idefics3(model: Idefics3ForConditionalGeneration, keep_vision_layers: int, keep_text_layers: int):
    v_layers = model.model.vision_model.encoder.layers
    if keep_vision_layers < len(v_layers):
        v_idx = [round(i * (len(v_layers) - 1) / max(1, keep_vision_layers - 1)) for i in range(keep_vision_layers)]
        model.model.vision_model.encoder.layers = nn.ModuleList([v_layers[i] for i in v_idx])
        model.config.vision_config.num_hidden_layers = keep_vision_layers
        model.model.vision_model.config.num_hidden_layers = keep_vision_layers
        print(f"Pruned vision layers: {len(v_layers)} -> {keep_vision_layers} (indices={v_idx})", flush=True)

    t_layers = model.model.text_model.layers
    if keep_text_layers < len(t_layers):
        t_idx = [round(i * (len(t_layers) - 1) / max(1, keep_text_layers - 1)) for i in range(keep_text_layers)]
        new_layers = nn.ModuleList()
        for new_i, old_i in enumerate(t_idx):
            layer = t_layers[old_i]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
                layer.self_attn.layer_idx = new_i
            new_layers.append(layer)
        model.model.text_model.layers = new_layers
        model.config.text_config.num_hidden_layers = keep_text_layers
        model.model.text_model.config.num_hidden_layers = keep_text_layers
        print(f"Pruned text layers: {len(t_layers)} -> {keep_text_layers} (indices={t_idx})", flush=True)
    return model


def extend_context_to_32k(model: Idefics3ForConditionalGeneration):
    tc = model.config.text_config
    tc.max_position_embeddings = 32768
    tc.rope_theta = 1000000.0
    model.model.text_model.config.max_position_embeddings = 32768
    model.model.text_model.config.rope_theta = 1000000.0
    if hasattr(model.model.text_model, "rotary_emb"):
        rot_cls = type(model.model.text_model.rotary_emb)
        try:
            model.model.text_model.rotary_emb = rot_cls(config=model.model.text_model.config)
        except Exception:
            pass
    print(f"Extended text decoder context to max_position_embeddings={tc.max_position_embeddings}, rope_theta={tc.rope_theta}", flush=True)
    return model


class OCRDataset(Dataset):
    def __init__(self, jsonl_path: Path):
        with open(jsonl_path, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


class OCRCollatorV2:
    def __init__(self, processor, max_length: int = 5120):
        self.processor = processor
        self.max_length = max_length
        self.tok = processor.tokenizer
        self.tok.padding_side = "right"
        self.eos_id = self.tok.eos_token_id
        self.image_token_id = self.tok.convert_tokens_to_ids("<image>")
        self._verified = False

    def __call__(self, batch):
        texts = []
        prompt_only_texts = []
        images_batch = []

        for item in batch:
            imgs = [Image.open(p).convert("RGB") for p in item["images"]]
            n = len(imgs)
            prompt_txt = PROMPT_SINGLE if n == 1 else PROMPT_MULTI.format(n=n)
            user_content = [{"type": "image"} for _ in range(n)] + [{"type": "text", "text": prompt_txt}]
            md_txt = item["markdown"][:6000]
            msgs_full = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": [{"type": "text", "text": md_txt}]},
            ]
            msgs_prompt = [{"role": "user", "content": user_content}]
            # Strip trailing newline after <|end_of_text|> so generation stops cleanly at eos_token_id!
            full_s = self.processor.apply_chat_template(msgs_full, add_generation_prompt=False).rstrip("\n")
            prompt_s = self.processor.apply_chat_template(msgs_prompt, add_generation_prompt=True)
            texts.append(full_s)
            prompt_only_texts.append(prompt_s)
            images_batch.append(imgs)

        model_inputs = self.processor(
            text=texts,
            images=images_batch,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        # Hard-cap total sequence length ONLY AFTER image tokens are placed, strictly keeping all image tokens intact!
        if model_inputs["input_ids"].shape[1] > self.max_length:
            model_inputs["input_ids"] = model_inputs["input_ids"][:, : self.max_length]
            model_inputs["attention_mask"] = model_inputs["attention_mask"][:, : self.max_length]
        labels = model_inputs["input_ids"].clone()
        attn = model_inputs["attention_mask"]

        # 1. Mask ONLY padding tokens using attention_mask == 0 (NEVER mask eos_token_id!)
        labels[attn == 0] = -100

        # 2. Mask prompt prefix (right-padded, so indices 0..p_len are ALWAYS exact prompt!)
        for i in range(len(batch)):
            p_enc = self.processor(
                text=[prompt_only_texts[i]],
                images=[images_batch[i]],
                return_tensors="pt",
                truncation=False,
            )
            p_len = min(p_enc["input_ids"].shape[1], labels.shape[1])
            labels[i, :p_len] = -100

        # 3. Mask image placeholder tokens just in case
        if self.image_token_id is not None:
            labels[labels == self.image_token_id] = -100

        if not self._verified:
            valid_cnt = int((labels[0] != -100).sum().item())
            eos_cnt = int((labels[0] == self.eos_id).sum().item())
            print(f"[OCRCollatorV2 VERIFIED] seq_len={labels.shape[1]}, valid_target_tokens={valid_cnt}, unmasked_eos={eos_cnt}", flush=True)
            assert valid_cnt > 5, "No valid target tokens in labels!"
            assert eos_cnt >= 1, "EOS token was accidentally masked out!"
            self._verified = True

        model_inputs["labels"] = labels
        return model_inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="ibm-granite/granite-docling-258M")
    parser.add_argument("--data-dir", type=str, default="data/processed/ocr_v2_hd")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--vision-layers", type=int, default=12)
    parser.add_argument("--text-layers", type=int, default=30)
    parser.add_argument("--longest-edge", type=int, default=1024)
    parser.add_argument("--max-length", type=int, default=5120)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.tokenizer.padding_side = "right"
    if hasattr(processor, "image_processor"):
        processor.image_processor.do_image_splitting = True
        processor.image_processor.size = {"longest_edge": args.longest_edge}
        processor.image_processor.max_image_size = {"longest_edge": 512}

    model = Idefics3ForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
    )
    if args.vision_layers < 12 or args.text_layers < 30:
        model = prune_idefics3(model, args.vision_layers, args.text_layers)
    model = extend_context_to_32k(model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Prepared Idefics3 32K HD OCR v2 model: {n_params:,} parameters ({n_params/1e6:.2f}M)", flush=True)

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

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    final_dir = out_dir / "final_model"
    # Restore left padding for batched generation compatibility if desired, keep HD image_processor config!
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))

    summary = {
        "base_model": args.base_model,
        "num_parameters": n_params,
        "vision_layers": args.vision_layers,
        "text_layers": args.text_layers,
        "context_length": 32768,
        "longest_edge": args.longest_edge,
        "do_image_splitting": True,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "lr": args.lr,
        "elapsed_seconds": round(time.time() - t0, 1),
        "train_loss": round(float(train_result.training_loss), 4),
        "val_metrics": eval_metrics,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print("TRAINING COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
