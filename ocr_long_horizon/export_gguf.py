import os
"""
Export our trained Idefics3 32K OCR VLM to GGUF (f16 + q8_0) + mmproj-f16.gguf
for llama.cpp and Ollama, and write ready-to-run Ollama Modelfile + Dockerfile.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

CONVERTER = os.environ.get("LLAMA_CPP_CONVERTER", "convert_hf_to_gguf.py")


def run_cmd(cmd):
    print(">>", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:", res.stdout[-600:])
        print("STDERR:", res.stderr[-600:])
    return res.returncode == 0, res.stdout + "\n" + res.stderr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--repo-name", type=str, required=True)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    gguf_dir = model_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    report = {"gguf_exported": False, "mmproj_exported": False, "files": {}}

    # 1. Text decoder GGUF (Q8_0 & F16)
    q8_path = gguf_dir / f"{args.repo_name}-q8_0.gguf"
    ok_q8, _ = run_cmd([py, CONVERTER, str(model_dir), "--outfile", str(q8_path), "--outtype", "q8_0"])
    if ok_q8 and q8_path.exists():
        report["gguf_exported"] = True
        report["files"][q8_path.name] = round(q8_path.stat().st_size / 1e6, 1)

    f16_path = gguf_dir / f"{args.repo_name}-f16.gguf"
    ok_f16, _ = run_cmd([py, CONVERTER, str(model_dir), "--outfile", str(f16_path), "--outtype", "f16"])
    if ok_f16 and f16_path.exists():
        report["gguf_exported"] = True
        report["files"][f16_path.name] = round(f16_path.stat().st_size / 1e6, 1)

    # 2. Vision mmproj GGUF
    mmproj_path = gguf_dir / f"{args.repo_name}-mmproj-f16.gguf"
    ok_mm, _ = run_cmd([py, CONVERTER, str(model_dir), "--mmproj", "--outfile", str(mmproj_path), "--outtype", "f16"])
    if ok_mm and mmproj_path.exists():
        report["mmproj_exported"] = True
        report["files"][mmproj_path.name] = round(mmproj_path.stat().st_size / 1e6, 1)

    # 3. Ollama Modelfile
    modelfile = f"""FROM ./gguf/{q8_path.name if ok_q8 else f16_path.name}
ADAPTER ./gguf/{mmproj_path.name}
PARAMETER num_ctx 32768
PARAMETER temperature 0.0
PARAMETER repeat_penalty 1.05
SYSTEM You are a precise multilingual long-horizon document OCR engine. Convert document pages to clean Markdown in reading order.
"""
    (model_dir / "Modelfile").write_text(modelfile, encoding="utf-8")

    # 4. Local Docker serving recipe (vLLM OpenAI-compatible 32K server)
    dockerfile = f"""FROM vllm/vllm-openai:latest
ENV HF_HUB_ENABLE_HF_TRANSFER=1
EXPOSE 8000
ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server", \\
  "--model", "ibrahima2222/{args.repo_name}", \\
  "--max-model-len", "32768", \\
  "--limit-mm-per-prompt", "image=100", \\
  "--port", "8000"]
"""
    (model_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    (gguf_dir / "gguf_report.json").write_text(json.dumps(report, indent=2))
    print("GGUF EXPORT REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
