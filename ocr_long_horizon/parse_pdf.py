"""
One-Shot Long-Horizon (32K Context) Local PDF-to-Markdown Parser CLI.
Supports:
  - Local Hugging Face Transformers (`--backend transformers`)
  - Local vLLM / SGLang / Ollama OpenAI-compatible server (`--backend openai --base-url ...`)
Parses up to 100-page PDFs cleanly using pypdfium2 (no Poppler system dependency required!).
"""
import argparse
import base64
import io
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image


def render_pdf_pages(pdf_path: str, longest_edge: int = 1024, max_pages: int = 100):
    pdf = pdfium.PdfDocument(pdf_path)
    n = min(len(pdf), max_pages)
    images = []
    for i in range(n):
        page = pdf[i]
        w, h = page.get_size()
        scale = min(max(longest_edge / max(w, h, 1.0), 1.0), 3.0)
        im = page.render(scale=scale).to_pil().convert("RGB")
        iw, ih = im.size
        if max(iw, ih) > longest_edge:
            s = longest_edge / float(max(iw, ih))
            im = im.resize((max(32, int(round(iw * s))), max(32, int(round(ih * s)))), Image.Resampling.LANCZOS)
        images.append(im)
    pdf.close()
    return images


def parse_local_transformers(model_id: str, images, pages_per_shot: int = 4):
    import torch
    from transformers import AutoProcessor, Idefics3ForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_id)
    if hasattr(processor, "image_processor"):
        processor.image_processor.do_image_splitting = True
        processor.image_processor.size = {"longest_edge": 1024}
        processor.image_processor.max_image_size = {"longest_edge": 512}
    model = Idefics3ForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device).eval()

    chunks = []
    for start in range(0, len(images), pages_per_shot):
        batch_imgs = images[start : start + pages_per_shot]
        n = len(batch_imgs)
        prompt_txt = (
            "Convert this document page to clean Markdown."
            if n == 1
            else f"Convert all {n} document pages to clean Markdown in reading order, separating each page with <!-- Page N -->."
        )
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in batch_imgs] + [{"type": "text", "text": prompt_txt}]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        enc = processor(text=[prompt], images=[batch_imgs], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=min(28000, n * 650), do_sample=False, repetition_penalty=1.05)
        txt = processor.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        chunks.append(txt)
    return "\n\n".join(chunks)


def parse_openai_server(base_url: str, model_name: str, images, pages_per_shot: int = 10):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key="local")
    chunks = []
    for start in range(0, len(images), pages_per_shot):
        batch_imgs = images[start : start + pages_per_shot]
        content = []
        for im in batch_imgs:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({
            "type": "text",
            "text": f"Convert all {len(batch_imgs)} document pages to clean Markdown in reading order, separating each page with <!-- Page N -->.",
        })
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": content}],
            temperature=0.0,
            max_tokens=min(28000, len(batch_imgs) * 650),
        )
        chunks.append((resp.choices[0].message.content or "").strip())
    return "\n\n".join(chunks)


def main():
    parser = argparse.ArgumentParser(description="Local 32K Long-Horizon PDF-to-Markdown OCR CLI")
    parser.add_argument("pdf", type=str, help="Path to input PDF")
    parser.add_argument("--model", type=str, default="ibrahima2222/ocr-long-horizon-258m")
    parser.add_argument("--backend", choices=["transformers", "openai"], default="transformers")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1", help="For vLLM/SGLang/Ollama")
    parser.add_argument("--pages-per-shot", type=int, default=10, help="Pages packed into one 32K forward pass (up to 100)")
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    imgs = render_pdf_pages(args.pdf, max_pages=args.max_pages)
    if args.backend == "transformers":
        md = parse_local_transformers(args.model, imgs, pages_per_shot=args.pages_per_shot)
    else:
        md = parse_openai_server(args.base_url, args.model, imgs, pages_per_shot=args.pages_per_shot)

    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"Wrote {len(md):,} chars ({len(imgs)} pages) -> {args.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
