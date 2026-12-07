#!/usr/bin/env python3
"""Visual sanity check: show one edit, portability query, and locality query.

This is a generation demo, not the token-level benchmark. It loads the trained
adapter and prints the actual model answer for a real KnowEdit record.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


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


def first_string(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            out = first_string(item)
            if out:
                return out
    return ""


def resolve_adapter(adapter: str) -> str:
    path = Path(adapter)
    if path.exists():
        return str(path)
    print(f"downloading adapter: {adapter}")
    return snapshot_download(repo_id=adapter)


def load_model(model_name: str, adapter: Optional[str], use_4bit: bool, device: str):
    kwargs = dict(trust_remote_code=True, dtype=torch.bfloat16)
    if device.startswith("cuda"):
        kwargs["device_map"] = {"": int(device.split(":")[-1]) if ":" in device else 0}
    if use_4bit and device.startswith("cuda"):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if adapter:
        model = PeftModel.from_pretrained(model, resolve_adapter(adapter))
    if not device.startswith("cuda"):
        model = model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_fast=False,
    )
    # Qwen uses <|endoftext|> as pad/eod.
    tokenizer.pad_token_id = getattr(tokenizer, "eod_id", tokenizer.eos_token_id)
    return model, tokenizer


def edit_prompt(prompt: str, target: str, query: str) -> str:
    return (
        "Please acknowledge the updated information provided below and respond to the subsequent query.\n\n"
        "[Updated Information]:\n" + prompt + " " + target + "\n\n[Query]:\n" + query
    )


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


def first_item(record: Dict[str, Any], field: str) -> Optional[Dict[str, Any]]:
    for values in (record.get(field) or {}).values():
        if values:
            return values[0]
    return None


def main() -> None:
    load_env()
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen-7B-Chat")
    p.add_argument("--adapter", default=None, help="local adapter dir or HF repo id")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no-4bit", dest="use_4bit", action="store_false")
    args = p.parse_args()

    adapter = args.adapter or os.environ.get("HF_ADAPTER_REPO", "")
    if not adapter:
        raise SystemExit("Provide --adapter or set HF_ADAPTER_REPO in .env")

    raw = json.loads(args.data_dir.read_text())
    record = raw[args.index]
    prompt = first_string(record.get("prompt", record.get("text")))
    target = first_string(record.get("target_new", record.get("labels")))
    if not prompt or not target:
        raise SystemExit("Record has no prompt/target")

    model, tokenizer = load_model(args.model, adapter, args.use_4bit, args.device)

    print(f"\n=== RECORD {args.index} ===")
    print(f"edit prompt : {prompt}")
    print(f"edit target : {target}")

    answer = generate(model, tokenizer, edit_prompt(prompt, target, prompt), args.max_new_tokens, args.device)
    print(f"\n[1] EDIT\nmodel: {answer}\nexpected: {target}")

    port = first_item(record, "portability")
    if port:
        q = first_string(port.get("prompt"))
        expected = first_string(port.get("ground_truth"))
        answer = generate(model, tokenizer, edit_prompt(prompt, target, q), args.max_new_tokens, args.device)
        print(f"\n[2] PORTABILITY\nquery: {q}\nmodel: {answer}\nexpected: {expected}")
    else:
        print("\n[2] PORTABILITY\nno portability item for this record")

    loc = first_item(record, "locality")
    if loc:
        q = first_string(loc.get("prompt"))
        expected = first_string(loc.get("ground_truth"))
        answer = generate(model, tokenizer, edit_prompt(prompt, target, q), args.max_new_tokens, args.device)
        print(f"\n[3] LOCALITY\nquery: {q}\nmodel: {answer}\nexpected: {expected}")
    else:
        print("\n[3] LOCALITY\nno locality item for this record")


if __name__ == "__main__":
    main()
