#!/usr/bin/env python3
"""Stage 0: verify the software stack and the GPU.

Checks that this is a CUDA build that knows sm_120 (Blackwell), runs a
matmul benchmark, and prints the versions that matter for reproducibility.
"""

from __future__ import annotations

import argparse
import platform
import time

import torch


def fmt_bytes(n: int) -> str:
    return f"{n / 2**30:.2f} GiB"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=8192, help="matmul matrix size")
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    print(f"python      : {platform.python_version()} ({platform.platform()})")
    print(f"torch       : {torch.__version__}")
    print(f"torch cuda  : {torch.version.cuda}")
    print(f"cuda avail  : {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")

    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"gpu         : {props.name}")
    print(f"capability  : {cap} (sm_{cap[0]}{cap[1]})")
    print(f"sm count    : {props.multi_processor_count}")
    print(f"vram total  : {fmt_bytes(props.total_memory)}")
    if cap < (12, 0):
        print("WARNING: expected sm_120 (Blackwell) or newer")

    for name in ("transformers", "peft", "accelerate", "bitsandbytes", "einops"):
        try:
            mod = __import__(name)
            print(f"{name:<12}: {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # pragma: no cover - diagnostic only
            print(f"{name:<12}: MISSING ({exc})")

    # Warm up, then time a plain fp32 matmul (easy to compare across machines).
    n = args.size
    a = torch.randn(n, n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, n, device="cuda", dtype=torch.float32)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(args.iters):
        a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / args.iters
    tflops = 2 * n**3 / dt / 1e12
    print(f"matmul      : {n}^3 fp32 {dt * 1e3:.1f} ms -> {tflops:.1f} TFLOP/s")
    print(f"peak vram   : {fmt_bytes(torch.cuda.max_memory_allocated())} allocated")

    # A tiny training step so we know autograd works on this card.
    lin = torch.nn.Linear(1024, 1024).cuda()
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
    x = torch.randn(64, 1024, device="cuda")
    for _ in range(3):
        loss = lin(x).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    print(f"train step  : OK (loss {loss.item():.4f})")
    print(f"peak vram   : {fmt_bytes(torch.cuda.max_memory_allocated())} allocated")


if __name__ == "__main__":
    main()
