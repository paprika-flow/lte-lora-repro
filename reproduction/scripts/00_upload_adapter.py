#!/usr/bin/env python3
"""Upload the trained LoRA adapter to a public Hugging Face model repo."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi


def load_env(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


MODEL_CARD = """---
base_model: {base_model}
library_name: peft
tags:
- lora
- knowledge-editing
- lte
license: apache-2.0
---

# LTE-LoRA adapter — Qwen-7B-Chat

LoRA adapter for the LTE-LoRA reproduction.

- Base model: `{base_model}`
- Training: 60k LTE alignment examples, 1 epoch
- LoRA: r=64, alpha=16, dropout=0.05
- Trainable parameters: 143.1M (1.82%)
- Hardware: 1x RTX 5090 32GB
- Evaluation: first 200 examples per KnowEdit benchmark

This is a **preliminary 1-epoch adapter**, not the paper's 3-epoch checkpoint.

Code: {code_url}
"""


def main() -> None:
    load_env()
    p = argparse.ArgumentParser()
    p.add_argument("--adapter-dir", type=Path,
                   default=Path(os.environ.get("HF_ADAPTER_SOURCE", "outputs/lte-lora-qwen-7b")))
    p.add_argument("--repo-id", default=os.environ.get("HF_ADAPTER_REPO", ""))
    p.add_argument("--base-model", default=os.environ.get("HF_BASE_MODEL", "Qwen/Qwen-7B-Chat"))
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    repo_id = args.repo_id.strip()
    if not token:
        raise SystemExit("HF_TOKEN is empty. Put a write token in .env.")
    if not repo_id or "your-username" in repo_id:
        raise SystemExit("Set HF_ADAPTER_REPO in .env to your real repo id.")

    adapter_dir = args.adapter_dir
    weights = adapter_dir / "adapter_model.safetensors"
    config = adapter_dir / "adapter_config.json"
    if not weights.is_file() or not config.is_file():
        raise SystemExit(f"Missing adapter files in {adapter_dir}")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copy2(weights, stage / "adapter_model.safetensors")
        cfg = json.loads(config.read_text())
        cfg["base_model_name_or_path"] = args.base_model
        (stage / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        code_url = os.environ.get("GITHUB_REPO_URL", "").strip() or "TODO: code repository"
        (stage / "README.md").write_text(
            MODEL_CARD.format(base_model=args.base_model, code_url=code_url)
        )

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload LTE-LoRA adapter",
        )

    print(f"Uploaded: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
