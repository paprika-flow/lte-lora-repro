#!/usr/bin/env python3
"""Batch-editing evaluation with top-k retrieval.

Paper protocol:
  batch sizes 1, 10, 100, 1000
  retrieval k = 3
  four KnowEdit benchmarks
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import List

from retrieval_core import (
    Retriever,
    evaluate_records,
    load_env,
    load_model,
    load_records,
    summarize,
)


def parse_sizes(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def main() -> None:
    load_env()
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen-7B-Chat")
    p.add_argument("--adapter", default=os.environ.get("HF_ADAPTER_REPO", "outputs/lte-lora-qwen-7b"))
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--batch-sizes", default="1,10,100,1000")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-queries", type=int, default=0, help="0 = full test set")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retriever", default="sentence-transformers/multi-qa-mpnet-base-dot-v1")
    p.add_argument("--retriever-device", default="cuda")
    p.add_argument("--output-dir", type=Path, default=Path("extension/results/batch"))
    p.add_argument("--no-4bit", dest="use_4bit", action="store_false")
    args = p.parse_args()

    records = load_records(args.data_dir)
    benchmark = args.data_dir.parent.name
    order = list(range(len(records)))
    random.Random(args.seed).shuffle(order)

    model, tokenizer = load_model(args.model, args.adapter, args.use_4bit)
    retriever = Retriever(args.retriever, args.retriever_device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    output = {"benchmark": benchmark, "k": args.k, "results": []}
    for batch_size in parse_sizes(args.batch_sizes):
        if batch_size > len(records):
            print(f"skip batch size {batch_size}: only {len(records)} records")
            continue
        total_batches = len(records) // batch_size
        print(f"\n{benchmark}: batch_size={batch_size} total_batches={total_batches}", flush=True)
        rows = []
        for start in range(0, len(records) - batch_size + 1, batch_size):
            if args.max_queries and len(rows) >= args.max_queries:
                break
            batch_idx = start // batch_size + 1
            batch = [records[i] for i in order[start : start + batch_size]]
            remaining = args.max_queries - len(rows) if args.max_queries else 0
            rows.extend(
                evaluate_records(
                    model,
                    tokenizer,
                    queries=batch,
                    bank_records=batch,
                    retriever=retriever,
                    k=args.k,
                    device="cuda",
                    max_queries=remaining,
                )
            )
            if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == total_batches:
                quick = summarize(rows)
                print(
                    f"  {benchmark} N={batch_size} batch={batch_idx}/{total_batches} "
                    f"n={len(rows)} edit={100 * (quick['edit_success'] or 0):.1f} "
                    f"port={100 * (quick['portability'] or 0):.1f} "
                    f"loc={100 * (quick['locality'] or 0):.1f}",
                    flush=True,
                )
        if args.max_queries:
            rows = rows[: args.max_queries]
        summary = summarize(rows)
        output["results"].append({"batch_size": batch_size, "summary": summary, "records": rows})
        print(
            f"{benchmark} batch={batch_size:>4} n={summary['n']:>4} "
            f"edit={100 * (summary['edit_success'] or 0):.2f} "
            f"port={100 * (summary['portability'] or 0):.2f} "
            f"loc={100 * (summary['locality'] or 0):.2f}"
        )

    out_path = args.output_dir / f"{benchmark}_batch.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
