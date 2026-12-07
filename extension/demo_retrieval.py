#!/usr/bin/env python3
"""Visual retrieval test: show top-k facts and generated answers for one edit."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from retrieval_core import Retriever, first_string, knowledge_edit_template, load_env, load_model, load_records, make_fact


def first_item(record: Dict[str, Any], field: str) -> Optional[Dict[str, Any]]:
    for values in (record.get(field) or {}).values():
        if values:
            return values[0]
    return None


def generate(model, tokenizer, user_prompt: str, max_new_tokens: int, device: str) -> str:
    text = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def main() -> None:
    load_env()
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen-7B-Chat")
    p.add_argument("--adapter", default=None)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--bank-size", type=int, default=10)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-4bit", dest="use_4bit", action="store_false")
    args = p.parse_args()

    adapter = args.adapter or os.environ.get("HF_ADAPTER_REPO", "")
    if not adapter:
        raise SystemExit("Provide --adapter or set HF_ADAPTER_REPO in .env")

    records = load_records(args.data_dir)
    if not records:
        raise SystemExit("empty test file")
    index = min(max(0, args.index), len(records) - 1)
    bank_size = min(max(args.k, args.bank_size, index + 1), len(records))
    bank = records[:bank_size]
    record = records[index]

    prompt = first_string(record.get("prompt"))
    target = first_string(record.get("target_new"))
    if not prompt or not target:
        raise SystemExit("record has no prompt/target")

    model, tokenizer = load_model(args.model, adapter, args.use_4bit, args.device)
    retriever = Retriever("sentence-transformers/multi-qa-mpnet-base-dot-v1", device=args.device)
    bank_facts = [make_fact(first_string(r.get("prompt")), first_string(r.get("target_new"))) for r in bank]
    bank_emb = retriever.encode([first_string(r.get("prompt")) for r in bank])

    def ask(query: str) -> tuple[str, str]:
        facts = retriever.retrieve(query, bank_emb, bank_facts, args.k)
        answer = generate(
            model,
            tokenizer,
            knowledge_edit_template(facts, query),
            args.max_new_tokens,
            args.device,
        )
        return answer, "\n".join(f"  {i + 1}. {f}" for i, f in enumerate(facts))

    print(f"\n=== RECORD {index} / bank={bank_size} / k={args.k} ===")
    print(f"edit prompt : {prompt}")
    print(f"edit target : {target}")

    answer, facts = ask(prompt)
    print(f"\n[1] EDIT\nretrieved:\n{facts}\nmodel: {answer}\nexpected: {target}")

    port = first_item(record, "portability")
    if port:
        q = first_string(port.get("prompt"))
        expected = first_string(port.get("ground_truth"))
        answer, facts = ask(q)
        print(f"\n[2] PORTABILITY\nquery: {q}\nretrieved:\n{facts}\nmodel: {answer}\nexpected: {expected}")
    else:
        print("\n[2] PORTABILITY\nno portability item for this record")

    loc = first_item(record, "locality")
    if loc:
        q = first_string(loc.get("prompt"))
        expected = first_string(loc.get("ground_truth"))
        answer, facts = ask(q)
        print(f"\n[3] LOCALITY\nquery: {q}\nretrieved:\n{facts}\nmodel: {answer}\nexpected: {expected}")
    else:
        print("\n[3] LOCALITY\nno locality item for this record")


if __name__ == "__main__":
    main()
