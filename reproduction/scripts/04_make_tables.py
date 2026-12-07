#!/usr/bin/env python3
"""Stage 4: collect 03_eval_lte.py outputs and compare with the paper.

Usage:
  python reproduction/scripts/04_make_tables.py --results-dir results/eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PAPER = {
    "ZsRE": {"edit_success": 99.59, "portability": 80.16, "locality": 78.28, "fluency": 543.35},
    "WikiBio": {"edit_success": 99.75, "portability": None, "locality": 80.34, "fluency": 620.05},
    "wiki_recent": {"edit_success": 99.68, "portability": 87.40, "locality": 83.77, "fluency": 587.90},
    "wiki_counterfact": {"edit_success": 99.35, "portability": 85.33, "locality": 85.20, "fluency": 593.51},
}
AVERAGE = {"edit_success": 99.59, "portability": 84.30, "locality": 81.90, "fluency": 586.20}


def fmt(value, pct: bool) -> str:
    if value is None:
        return "—"
    return f"{100 * value:.2f}" if pct else f"{value:.2f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=Path("reproduction/results/eval"))
    p.add_argument("--out", type=Path, default=Path("reproduction/results/comparison.md"))
    args = p.parse_args()

    rows = {}
    for path in sorted(args.results_dir.glob("*.json")):
        data = json.loads(path.read_text())
        summary = data.get("summary", data)
        rows[summary["benchmark"]] = summary

    lines = [
        "| Benchmark | Edit Succ. (ours / paper) | Portability (ours / paper) | Locality (ours / paper) | Fluency (ours / paper) |",
        "|---|---|---|---|---|",
    ]
    collected = {k: [] for k in ("edit_success", "portability", "locality", "fluency")}

    for name, paper in PAPER.items():
        ours = rows.get(name, {})
        cells = []
        for key in ("edit_success", "portability", "locality", "fluency"):
            value = ours.get(key)
            if value is not None:
                collected[key].append(value)
            cells.append(f"{fmt(value, True)} / {fmt(paper[key], False)}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    avg_cells = []
    for key in ("edit_success", "portability", "locality", "fluency"):
        value = sum(collected[key]) / len(collected[key]) if collected[key] else None
        avg_cells.append(f"{fmt(value, True)} / {fmt(AVERAGE[key], False)}")
    lines.append("| Average | " + " | ".join(avg_cells) + " |")

    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
