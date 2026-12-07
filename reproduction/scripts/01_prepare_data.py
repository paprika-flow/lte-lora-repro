#!/usr/bin/env python3
"""Stage 1: fetch the LTE 60k alignment set and make a deterministic split.

Raw data: https://huggingface.co/datasets/YuxinJiang/LTE_train_data
Format  : list of {"id": str, "conversations": [{"from": "human"|"gpt", "value": str}, ...]}
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

HF_REPO = "YuxinJiang/LTE_train_data"
HF_FILE = "LTE_train_data.json"


def download(raw_path: Path) -> None:
    from huggingface_hub import hf_hub_download

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {HF_REPO}/{HF_FILE} -> {raw_path}")
    path = hf_hub_download(
        repo_id=HF_REPO,
        filename=HF_FILE,
        repo_type="dataset",
        local_dir=str(raw_path.parent),
    )
    print(f"downloaded to {path}")


def validate(rows: list[dict]) -> None:
    for i, row in enumerate(rows):
        conv = row.get("conversations")
        if not isinstance(conv, list) or len(conv) < 2:
            raise ValueError(f"row {i} ({row.get('id')}) has no conversation")
        if conv[0].get("from") != "human" or conv[-1].get("from") != "gpt":
            raise ValueError(f"row {i} ({row.get('id')}) is not human -> gpt")


def source_of(row: dict) -> str:
    # e.g. identity_0_zsre_train -> zsre
    parts = row["id"].split("_")
    return parts[-2] if len(parts) >= 3 else row["id"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw/LTE_train_data.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    if args.force_download or not args.raw.exists():
        download(args.raw)

    rows = json.loads(args.raw.read_text())
    if not isinstance(rows, list):
        raise ValueError("expected a JSON list")
    validate(rows)
    print(f"loaded {len(rows):,} rows from {args.raw}")

    rng = random.Random(args.seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    val_idx = set(indices[: args.val_size])
    train = [row for i, row in enumerate(rows) if i not in val_idx]
    val = [rows[i] for i in indices[: args.val_size]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val), ("train_all", rows)):
        path = args.out_dir / f"{name}.jsonl"
        with path.open("w") as fh:
            for row in split:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {len(split):,} rows -> {path}")

    counts = Counter(source_of(row) for row in rows)
    print("sources:", dict(counts.most_common()))
    lengths = sorted(len(row["conversations"][0]["value"]) for row in rows)
    print(
        "prompt chars: "
        f"mean={sum(lengths) / len(lengths):.0f} "
        f"p50={lengths[len(lengths) // 2]} "
        f"p95={lengths[int(len(lengths) * 0.95)]} "
        f"max={lengths[-1]}"
    )


if __name__ == "__main__":
    main()
