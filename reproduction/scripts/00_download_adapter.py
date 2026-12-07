#!/usr/bin/env python3
"""Download the public LTE-LoRA adapter from Hugging Face."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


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



def main() -> None:
    load_env()
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", default=os.environ.get("HF_ADAPTER_REPO", ""))
    p.add_argument("--out-dir", type=Path,
                   default=Path(os.environ.get("HF_ADAPTER_DIR", "outputs/lte-lora-qwen-7b")))
    args = p.parse_args()

    repo_id = args.repo_id.strip()
    if not repo_id or "your-username" in repo_id:
        raise SystemExit("Set HF_ADAPTER_REPO in .env to the real repo id.")

    token = os.environ.get("HF_TOKEN", "").strip() or None
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(args.out_dir),
        token=token,
    )
    print(f"Adapter downloaded to: {path}")


if __name__ == "__main__":
    main()
