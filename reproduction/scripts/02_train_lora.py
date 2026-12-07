#!/usr/bin/env python3
"""Stage 2: LTE alignment phase (LoRA / QLoRA) on a single GPU.

Defaults follow the LTE paper's LoRA settings (Table 9): r=64, alpha=16,
lr=3e-4, cosine, 3 epochs, max_len=2048, effective batch 128. On a 16 GB
card the 7B base model must be loaded in 4-bit (QLoRA); pass --no-4bit only
if you have enough VRAM.

The prompt/label construction is copied from the official LTE Qwen
finetune.py so the alignment data is tokenized exactly like the paper.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
import transformers
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

IGNORE_TOKEN_ID = -100
ROLE_MAP = {"human": "user", "gpt": "assistant"}


def preprocess(
    sources: List[List[Dict[str, str]]],
    tokenizer,
    max_len: int,
    system_message: str = "You are a helpful assistant.",
) -> Dict[str, List[List[int]]]:
    """Exact port of LTE's Qwen/finetune.py preprocess()."""
    roles = {"user": "<|im_start|>user", "assistant": "<|im_start|>assistant"}

    im_start = tokenizer.im_start_id
    im_end = tokenizer.im_end_id
    nl_tokens = tokenizer("\n").input_ids
    _system = tokenizer("system").input_ids + nl_tokens
    _user = tokenizer("user").input_ids + nl_tokens
    _assistant = tokenizer("assistant").input_ids + nl_tokens

    input_ids, targets = [], []
    for source in sources:
        source = [dict(s, **{"from": ROLE_MAP.get(s["from"], s["from"])}) for s in source]
        if roles[source[0]["from"]] != roles["user"]:
            source = source[1:]

        input_id, target = [], []
        system = [im_start] + _system + tokenizer(system_message).input_ids + [im_end] + nl_tokens
        input_id += system
        target += [im_start] + [IGNORE_TOKEN_ID] * (len(system) - 3) + [im_end] + nl_tokens
        assert len(input_id) == len(target)

        for sentence in source:
            role = roles[sentence["from"]]
            _input_id = (
                tokenizer(role).input_ids
                + nl_tokens
                + tokenizer(sentence["value"]).input_ids
                + [im_end]
                + nl_tokens
            )
            input_id += _input_id
            if role == "<|im_start|>user":
                _target = (
                    [im_start]
                    + [IGNORE_TOKEN_ID] * (len(_input_id) - 3)
                    + [im_end]
                    + nl_tokens
                )
            elif role == "<|im_start|>assistant":
                _target = (
                    [im_start]
                    + [IGNORE_TOKEN_ID] * len(tokenizer(role).input_ids)
                    + _input_id[len(tokenizer(role).input_ids) + 1 : -2]
                    + [im_end]
                    + nl_tokens
                )
            else:
                raise NotImplementedError(role)
            target += _target
        assert len(input_id) == len(target)
        input_ids.append(input_id[:max_len])
        targets.append(target[:max_len])

    return {"input_ids": input_ids, "labels": targets}


class LazyLTE(Dataset):
    """Tokenize on demand and cache; the 60k set averages ~300 tokens."""

    def __init__(self, rows: List[dict], tokenizer, max_len: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.cache: Dict[int, dict] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        if i not in self.cache:
            out = preprocess([self.rows[i]["conversations"]], self.tokenizer, self.max_len)
            self.cache[i] = {
                "input_ids": out["input_ids"][0],
                "labels": out["labels"][0],
            }
        return self.cache[i]


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[dict]) -> dict:
        max_len = max(len(f["input_ids"]) for f in features)
        batch = len(features)
        input_ids = torch.full((batch, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((batch, max_len), IGNORE_TOKEN_ID, dtype=torch.long)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long)
        for i, f in enumerate(features):
            n = len(f["input_ids"])
            input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
            labels[i, :n] = torch.tensor(f["labels"], dtype=torch.long)
            attention_mask[i, :n] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


class MeteredTrainer(Trainer):
    """Count tokens actually seen so throughput is measured, not guessed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokens_seen = 0
        self.supervised_tokens = 0

    def training_step(self, model, inputs, *args, **kwargs):
        self.tokens_seen += int(inputs["input_ids"].numel())
        self.supervised_tokens += int((inputs["labels"] != IGNORE_TOKEN_ID).sum())
        return super().training_step(model, inputs, *args, **kwargs)


def read_jsonl(path: Path) -> List[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen-7B-Chat")
    p.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/lte-lora-qwen-7b"))
    p.add_argument("--max-samples", type=int, default=0, help="0 = all; use a small number for a smoke run")
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--target-modules", default="c_attn,c_proj,w1,w2")
    p.add_argument("--no-4bit", action="store_true", help="load the base model in bf16 (needs >16 GB for 7B)")
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--optim", default="paged_adamw_8bit", choices=["adamw_torch", "paged_adamw_8bit", "adamw_bnb_8bit"])
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--logging-steps", type=int, default=1)
    p.add_argument("--save-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    transformers.set_seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    print(f"torch {torch.__version__} | cuda {torch.version.cuda} | gpu {torch.cuda.get_device_name(0)}")
    print(f"capability {torch.cuda.get_device_capability(0)}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        use_fast=False,
        model_max_length=args.max_len,
        padding_side="right",
    )
    tokenizer.pad_token_id = tokenizer.eod_id

    rows = read_jsonl(args.train_file)
    if args.max_samples and args.max_samples < len(rows):
        rng = random.Random(args.subset_seed)
        rows = rng.sample(rows, args.max_samples)
    print(f"training rows: {len(rows):,}")

    dataset = LazyLTE(rows, tokenizer, args.max_len)
    collator = PadCollator(tokenizer.pad_token_id)

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    config.use_cache = False

    model_kwargs = dict(
        config=config,
        trust_remote_code=True,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    if args.no_4bit:
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["torch_dtype"] = torch.bfloat16

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    if not args.no_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=not args.no_gradient_checkpointing,
        )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    if not args.no_gradient_checkpointing:
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        adam_beta2=0.95,
        max_grad_norm=1.0,
        logging_steps=args.logging_steps,
        logging_dir=str(args.output_dir / "runs"),
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        report_to=["tensorboard"],
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        optim=args.optim,
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = MeteredTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    t0 = time.perf_counter()
    train_output = trainer.train(resume_from_checkpoint=args.resume)
    wall = time.perf_counter() - t0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_state()

    metrics = dict(train_output.metrics)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30
    tokens_per_s = trainer.tokens_seen / wall if wall else 0.0
    summary = {
        "model": args.model,
        "train_file": str(args.train_file),
        "rows": len(rows),
        "epochs": args.epochs,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": args.batch_size * args.grad_accum,
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "targets": args.target_modules,
        },
        "load_in_4bit": not args.no_4bit,
        "wall_seconds": wall,
        "tokens_seen": trainer.tokens_seen,
        "supervised_tokens": trainer.supervised_tokens,
        "tokens_per_second": tokens_per_s,
        "peak_vram_allocated_gib": peak_alloc,
        "peak_vram_reserved_gib": peak_reserved,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        **{k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
    }
    (args.output_dir / "run_metrics.json").write_text(json.dumps(summary, indent=2))

    print("\n=== training summary ===")
    for key in (
        "rows",
        "epochs",
        "wall_seconds",
        "tokens_seen",
        "tokens_per_second",
        "train_loss",
        "peak_vram_allocated_gib",
        "peak_vram_reserved_gib",
    ):
        print(f"{key:>26}: {summary[key]}")
    print(f"adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
