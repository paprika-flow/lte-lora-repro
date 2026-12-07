#!/usr/bin/env python3
"""Stage 3: LTE-LoRA evaluation on the KnowEdit benchmarks.

This follows the authors' inference-phase metric exactly:

  EasyEdit/easyeditor/evaluate/evaluate.py :: compute_icl_edit_quality / icl_lm_eval

We do not import `easyeditor` itself because its top-level __init__ pulls in
BLIP2/Qformer code that needs an old transformers API. The two functions below
are a line-for-line port of the Qwen branch, so numbers are comparable.

Metrics are token-level (teacher forcing), not free generation:
  edit success = accuracy of target_new given the "updated information" prompt
  portability  = accuracy on Reasoning / Subject_Aliasing / Logical_Generalization
  locality     = pre/post agreement on Relation_Specificity / Forgetfulness

Usage:
  python reproduction/scripts/03_eval_lte.py \
    --model models/Qwen-7B-Chat \
    --adapter outputs/lte-lora-qwen-7b/checkpoint-200 \
    --data-dir third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json \
    --output results/eval_zsre.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_env(path: str = ".env") -> None:
    """Load KEY=VALUE lines into os.environ without overwriting existing vars."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))



# ---------------------------------------------------------------------------
# Ported from LTE/EasyEdit/easyeditor/evaluate/evaluate.py
# ---------------------------------------------------------------------------
def knowledge_edit_template(prompt: str, target_new: str, question: str) -> str:
    return (
        "Please acknowledge the updated information provided below and respond to the subsequent query.\n\n"
        "[Updated Information]:\n" + prompt + " " + target_new + "\n\n[Query]:\n" + question
    )


def icl_lm_eval(
    model,
    tokenizer,
    target: str,
    x: str,
    device: str,
    neighborhood: bool = False,
):
    target_ids = tokenizer(target, return_tensors="pt")["input_ids"].to(device)
    encodings = tokenizer(
        f"<|im_start|>user\n{x}<|im_end|>\n<|im_start|>assistant\n{target}<|im_end|>",
        return_tensors="pt",
    )
    input_ids = encodings["input_ids"].to(device)
    attention_mask = encodings["attention_mask"].to(device)
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    ans = torch.argmax(logits, dim=-1)[:, -(target_ids.size(1) + 2) : -2].squeeze()
    if neighborhood:
        return ans.squeeze().detach().cpu().numpy().tolist()
    return (
        torch.mean((ans == target_ids.to(ans.device).squeeze()).float(), dim=-1).detach().cpu().numpy().tolist(),
        ans.squeeze().detach().cpu().numpy().tolist(),
        target_ids.squeeze().detach().cpu().numpy().tolist(),
    )


def first_string(value: Any) -> str:
    """Data files store answers as str or nested lists of paraphrases."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            out = first_string(item)
            if out:
                return out
    return ""


def compute_record_metrics(
    model,
    tokenizer,
    record: Dict[str, Any],
    device: str,
) -> Dict[str, float]:
    prompt = first_string(record.get("prompt"))
    target_new = first_string(record.get("target_new"))
    new_fact = knowledge_edit_template(prompt, target_new, prompt)

    edit_acc, ans_ids, target_ids = icl_lm_eval(model, tokenizer, target_new, new_fact, device)
    out: Dict[str, float] = {
        "rewrite_acc": float(edit_acc),
        "target": tokenizer.decode(target_ids),
        "answer": tokenizer.decode(ans_ids),
    }

    rephrase = record.get("rephrase_prompt")
    if rephrase:
        rephrase_acc, _, _ = icl_lm_eval(
            model,
            tokenizer,
            target_new,
            knowledge_edit_template(prompt, target_new, first_string(rephrase)),
            device,
        )
        out["rephrase_acc"] = float(rephrase_acc)

    for key, values in (record.get("locality") or {}).items():
        if not values:
            continue
        accs = []
        for item in values:
            if not item:
                continue
            gt = first_string(item.get("ground_truth"))
            loc_prompt = first_string(item.get("prompt"))
            if not gt or not loc_prompt:
                continue
            pre = icl_lm_eval(model, tokenizer, gt, loc_prompt, device, neighborhood=True)
            post = icl_lm_eval(
                model,
                tokenizer,
                gt,
                knowledge_edit_template(prompt, target_new, loc_prompt),
                device,
                neighborhood=True,
            )
            accs.append(float(np.mean(np.equal(pre, post))))
        if accs:
            out[f"locality_{key}_acc"] = float(np.mean(accs))

    for key, values in (record.get("portability") or {}).items():
        if not values:
            continue
        accs = []
        for item in values:
            if not item:
                continue
            gt = first_string(item.get("ground_truth"))
            port_prompt = first_string(item.get("prompt"))
            if not gt or not port_prompt:
                continue
            acc, ans_ids, target_ids = icl_lm_eval(
                model,
                tokenizer,
                gt,
                knowledge_edit_template(prompt, target_new, port_prompt),
                device,
            )
            accs.append(float(acc))
        if accs:
            out[f"portability_{key}_acc"] = float(np.mean(accs))

    return out


def resolve_adapter(adapter: str) -> str:
    """Accept a local adapter directory or a Hugging Face model repo id."""
    path = Path(adapter)
    if path.exists():
        return str(path)
    print(f"Adapter not found locally; downloading from Hugging Face: {adapter}")
    return snapshot_download(repo_id=adapter)


def load_model(args):
    device = args.device
    kwargs = dict(trust_remote_code=True, dtype=torch.bfloat16)
    if device != "cpu":
        kwargs["device_map"] = {"": int(device.split(":")[-1]) if ":" in device else 0}
    if args.use_4bit and device != "cpu":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    if device == "cpu":
        model = model.to("cpu")
    model.eval()
    model.config.use_cache = False
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen-7B-Chat")
    p.add_argument("--adapter", default=None, help="LoRA checkpoint dir; omit for base/merged model")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--benchmark", default=None, help="name for reporting; defaults to parent dir")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no-4bit", dest="use_4bit", action="store_false")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    load_env()
    adapter = args.adapter or os.environ.get("HF_ADAPTER_REPO", "")
    if not adapter:
        raise SystemExit("Provide --adapter or set HF_ADAPTER_REPO in .env")
    args.adapter = resolve_adapter(adapter)

    benchmark = args.benchmark or args.data_dir.parent.name
    raw = json.loads(args.data_dir.read_text())
    if args.max_samples:
        raw = raw[: args.max_samples]

    records = []
    for r in raw:
        records.append(
            {
                "subject": r.get("subject", r.get("concept")),
                "prompt": r.get("prompt", r.get("text")),
                "target_new": r.get("target_new", r.get("labels")),
                "ground_truth": r.get("ground_truth"),
                "rephrase_prompt": r.get("rephrase_prompt"),
                "locality": r.get("locality", {}),
                "portability": r.get("portability", {}),
            }
        )

    print(f"benchmark={benchmark} records={len(records)}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        eos_token="<|endoftext|>",
        pad_token="<|extra_0|>",
        unk_token="<|endoftext|>",
        trust_remote_code=True,
    )
    model = load_model(args)

    per_record: List[Dict[str, float]] = []
    started = time.time()
    for i, record in enumerate(records):
        metrics = compute_record_metrics(model, tokenizer, record, args.device)
        per_record.append(metrics)
        if (i + 1) % 25 == 0 or i + 1 == len(records):
            elapsed = time.time() - started
            print(f"  {i + 1}/{len(records)} elapsed={elapsed:.0f}s")

    keys = sorted({k for m in per_record for k in m if k.endswith("_acc")})
    details = {
        key: float(np.mean([m[key] for m in per_record if key in m]))
        for key in keys
    }

    port_keys = [k for k in details if k.startswith("portability_")]
    loc_keys = [k for k in details if k.startswith("locality_")]
    summary = {
        "benchmark": benchmark,
        "n": len(per_record),
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "edit_success": details.get("rewrite_acc"),
        "rephrase": details.get("rephrase_acc"),
        "portability": float(np.mean([details[k] for k in port_keys])) if port_keys else None,
        "locality": float(np.mean([details[k] for k in loc_keys])) if loc_keys else None,
        "details": details,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "per_record": per_record}, indent=2))

    print("\n=== summary ===")
    for key, value in summary.items():
        if key == "details":
            for dk, dv in value.items():
                print(f"  {dk:>38}: {100 * dv:.2f}")
        elif isinstance(value, float):
            print(f"  {key:>38}: {100 * value:.2f}")
        else:
            print(f"  {key:>38}: {value}")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
