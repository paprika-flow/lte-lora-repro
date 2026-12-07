#!/usr/bin/env python3
"""Shared retrieval and token-level evaluation utilities.

Retrieval logic and prompt format are adapted from the authors' SeqEdit code:
  SeqEdit/easyeditor/evaluate/evaluate.py :: sentence_retrieval / knowledge_edit_template
  SeqEdit/easyeditor/models/ike/ike_main.py :: retrieval idea

The authors' text-model retrieval path is incomplete (it returns ['']), so this
module implements the paper-described retrieval memory explicitly.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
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


def make_fact(prompt: str, target: str) -> str:
    return f"{prompt} {target}"


def resolve_adapter(adapter: str) -> str:
    path = Path(adapter)
    if path.exists():
        return str(path)
    from huggingface_hub import snapshot_download

    print(f"Adapter not found locally; downloading from Hugging Face: {adapter}")
    return snapshot_download(repo_id=adapter)


def load_model(model_name: str, adapter: Optional[str], use_4bit: bool = True, device: str = "cuda"):
    kwargs: Dict[str, Any] = dict(
        trust_remote_code=True,
        device_map={"": 0} if device.startswith("cuda") else None,
        dtype=torch.bfloat16,
    )
    if use_4bit:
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
    model.config.use_cache = False

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
    tok.pad_token_id = tok.eod_id
    return model, tok


class Retriever:
    def __init__(self, model_name: str, device: str = "cuda"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        emb = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.atleast_2d(emb).astype(np.float32)

    def retrieve(self, query: str, bank_emb: np.ndarray, bank_facts: Sequence[str], k: int) -> List[str]:
        q = self.encode([query])[0]
        scores = bank_emb @ q
        top = np.argsort(-scores)[: max(1, min(k, len(bank_facts)))]
        return [bank_facts[int(i)] for i in top]


def load_records(path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(path.read_text())
    out: List[Dict[str, Any]] = []
    for record in raw:
        out.append(
            {
                "subject": record.get("subject", record.get("concept")),
                "prompt": record.get("prompt", record.get("text")),
                "target_new": record.get("target_new", record.get("labels")),
                "ground_truth": record.get("ground_truth"),
                "rephrase_prompt": record.get("rephrase_prompt"),
                "locality": record.get("locality") or {},
                "portability": record.get("portability") or {},
            }
        )
    return out


def knowledge_edit_template(facts: Sequence[str], question: str) -> str:
    """Exact multi-fact template from the authors' SeqEdit implementation."""
    if len(facts) == 1:
        return (
            "Please acknowledge the updated information provided below and respond to the subsequent question.\n\n"
            "[Updated Information]:\n" + facts[0] + "\n\n[Question]:\n" + question
        )
    prompt = (
        "Please acknowledge the updated information provided below and respond to the subsequent question.\n\n"
        "[Updated Information]:"
    )
    for i, fact in enumerate(facts):
        prompt += f"\n{i + 1}. {fact}"
    return prompt + "\n\n[Question]:\n" + question


def retrieval_metrics(retrieved: Sequence[str], correct_fact: str, prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}_retrieved_acc_1": float(bool(retrieved) and retrieved[0] == correct_fact),
        f"{prefix}_retrieved_acc_k": float(correct_fact in retrieved),
    }


def icl_lm_eval(
    model,
    tokenizer,
    target: str,
    x: str,
    device: str,
    neighborhood: bool = False,
):
    """Qwen branch of the authors' token-level metric."""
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


def evaluate_records(
    model,
    tokenizer,
    queries: Sequence[Dict[str, Any]],
    bank_records: Sequence[Dict[str, Any]],
    retriever: Retriever,
    k: int,
    device: str,
    max_queries: int = 0,
) -> List[Dict[str, Any]]:
    bank_facts = [
        make_fact(first_string(r.get("prompt")), first_string(r.get("target_new")))
        for r in bank_records
    ]
    bank_emb = retriever.encode([first_string(r.get("prompt")) for r in bank_records])

    def retrieve(query: str) -> List[str]:
        return retriever.retrieve(query, bank_emb, bank_facts, k)

    selected = list(queries)
    if max_queries and max_queries > 0:
        selected = selected[:max_queries]

    out: List[Dict[str, Any]] = []
    for record in selected:
        prompt = first_string(record.get("prompt"))
        target = first_string(record.get("target_new"))
        correct_fact = make_fact(prompt, target)

        facts = retrieve(prompt)
        edit_acc, _, _ = icl_lm_eval(model, tokenizer, target, knowledge_edit_template(facts, prompt), device)
        row: Dict[str, Any] = {
            "rewrite_acc": float(edit_acc),
            **retrieval_metrics(facts, correct_fact, "rewrite"),
        }

        rephrase = record.get("rephrase_prompt")
        if rephrase:
            rephrase = first_string(rephrase)
            facts = retrieve(rephrase)
            acc, _, _ = icl_lm_eval(
                model, tokenizer, target, knowledge_edit_template(facts, rephrase), device
            )
            row["rephrase_acc"] = float(acc)
            row.update(retrieval_metrics(facts, correct_fact, "rephrase"))

        for key, values in (record.get("locality") or {}).items():
            if not values:
                continue
            item = values[0]
            gt = first_string(item.get("ground_truth"))
            q = first_string(item.get("prompt"))
            if not gt or not q:
                continue
            pre = icl_lm_eval(model, tokenizer, gt, q, device, neighborhood=True)
            facts = retrieve(q)
            post = icl_lm_eval(
                model, tokenizer, gt, knowledge_edit_template(facts, q), device, neighborhood=True
            )
            row[f"locality_{key}_acc"] = float(np.mean(np.equal(pre, post)))
            row.update(retrieval_metrics(facts, correct_fact, f"locality_{key}"))

        for key, values in (record.get("portability") or {}).items():
            if not values:
                continue
            item = values[0]
            gt = first_string(item.get("ground_truth"))
            q = first_string(item.get("prompt"))
            if not gt or not q:
                continue
            facts = retrieve(q)
            acc, _, _ = icl_lm_eval(
                model, tokenizer, gt, knowledge_edit_template(facts, q), device
            )
            row[f"portability_{key}_acc"] = float(acc)
            row.update(retrieval_metrics(facts, correct_fact, f"portability_{key}"))

        out.append(row)
    return out


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    keys = sorted({k for row in rows for k in row if k.endswith("_acc")})
    details = {
        key: float(np.mean([row[key] for row in rows if key in row]))
        for key in keys
    }
    port_keys = [k for k in details if k.startswith("portability_") and "retrieved" not in k]
    loc_keys = [k for k in details if k.startswith("locality_") and "retrieved" not in k]
    return {
        "n": len(rows),
        "edit_success": details.get("rewrite_acc"),
        "portability": float(np.mean([details[k] for k in port_keys])) if port_keys else None,
        "locality": float(np.mean([details[k] for k in loc_keys])) if loc_keys else None,
        "details": details,
    }
