#!/usr/bin/env python3
"""Sequential-editing evaluation with top-k retrieval.

Paper protocol:
  stream sizes 1, 10, 100, 500, 1000
  retrieval k = 3
  four KnowEdit benchmarks

At each stream size N, the memory contains the first N edits in the stream.
This evaluates the same cumulative memory the paper describes at each checkpoint.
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
    p.add_argument("--stream-sizes", default="1,10,100,500,1000")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-queries", type=int, default=0, help="0 = evaluate all edits in the stream")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retriever", default="sentence-transformers/multi-qa-mpnet-base-dot-v1")
    p.add_argument("--retriever-device", default="cuda")
    p.add_argument("--output-dir", type=Path, default=Path("extension/results/sequential"))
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
    for stream_size in parse_sizes(args.stream_sizes):
        if stream_size > len(records):
            print(f"skip stream size {stream_size}: only {len(records)} records")
            continue
        print(f"\n{benchmark}: stream_size={stream_size}", flush=True)
        stream = [records[i] for i in order[:stream_size]]
        rows = evaluate_records(
            model,
            tokenizer,
            queries=stream,
            bank_records=stream,
            retriever=retriever,
            k=args.k,
            device="cuda",
            max_queries=args.max_queries,
        )
        summary = summarize(rows)
        output["results"].append({"stream_size": stream_size, "summary": summary, "records": rows})
        print(
            f"{benchmark} stream={stream_size:>4} n={summary['n']:>4} "
            f"edit={100 * (summary['edit_success'] or 0):.2f} "
            f"port={100 * (summary['portability'] or 0):.2f} "
            f"loc={100 * (summary['locality'] or 0):.2f}"
        )

    out_path = args.output_dir / f"{benchmark}_sequential.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
