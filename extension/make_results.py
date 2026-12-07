#!/usr/bin/env python3
"""Aggregate batch/sequential retrieval JSONs into markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_results(directory: Path, size_key: str):
    rows = []
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text())
        for entry in data.get("results", []):
            summary = entry["summary"]
            rows.append(
                {
                    "benchmark": data["benchmark"],
                    "size": entry[size_key],
                    "n": summary["n"],
                    "edit": summary["edit_success"],
                    "port": summary["portability"],
                    "loc": summary["locality"],
                }
            )
    return rows


def fmt(value):
    return "—" if value is None else f"{100 * value:.2f}"


def table(rows, size_label):
    lines = [
        f"| Benchmark | {size_label} | n | Edit | Port. | Loc. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['benchmark']} | {r['size']} | {r['n']} | "
            f"{fmt(r['edit'])} | {fmt(r['port'])} | {fmt(r['loc'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-dir", type=Path, default=Path("extension/results/batch"))
    p.add_argument("--sequential-dir", type=Path, default=Path("extension/results/sequential"))
    p.add_argument("--out", type=Path, default=Path("extension/results/summary.md"))
    args = p.parse_args()

    blocks = []
    if args.batch_dir.exists():
        rows = load_results(args.batch_dir, "batch_size")
        if rows:
            blocks.append("## Batch editing\n\n" + table(rows, "Batch"))
    if args.sequential_dir.exists():
        rows = load_results(args.sequential_dir, "stream_size")
        if rows:
            blocks.append("## Sequential editing\n\n" + table(rows, "Stream"))
    text = "\n\n".join(blocks) + "\n" if blocks else "No results found.\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
