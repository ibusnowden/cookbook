"""Inspect schemas, splits, and label distributions of permissive prompt-injection datasets."""
import os
from collections import Counter
from datasets import load_dataset

# Respect HF_HOME from environment (defaults to ~/.cache/huggingface)

DATASETS = [
    "deepset/prompt-injections",
    "jackhhao/jailbreak-classification",
    "leolee99/NotInject",
    "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1",
    "3nesdeniz/agentic-prompt-injection-5k",
    "3nesdeniz/agentic-prompt-injection-boundary-pairs",
    "microsoft/llmail-inject-challenge",
    "neuralchemy/Prompt-injection-dataset",
    "S-Labs/prompt-injection-dataset",
    "rgeada/tool-response-injections",
    "hendzh/PromptShield",
    "xTRam1/safe-guard-prompt-injection",
]

for name in DATASETS:
    print("=" * 80)
    print(f"DATASET: {name}")
    try:
        ds = load_dataset(name)
        print("Splits:", {k: len(v) for k, v in ds.items()})
        first_split = next(iter(ds.keys()))
        ex = ds[first_split][0]
        print("Columns:", list(ex.keys()))
        for k, v in ex.items():
            s = repr(v)
            if len(s) > 220:
                s = s[:220] + "..."
            print(f"  {k}: {s}")
        for col in ["label", "type", "is_injection", "category", "attack_type", "class"]:
            if col in ex:
                c = Counter(ds[first_split][col][:5000])
                print(f"  Distribution[{col}]:", c.most_common(10))
    except Exception as e:
        print(f"ERROR: {e}")
