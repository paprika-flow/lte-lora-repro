# Retrieval extension: batch and sequential editing

The reproduction puts one edit in the prompt. This extension retrieves the top-3 edits from a bank and inserts them into the prompt, following the paper's inference-phase protocol.

It is inference-only and reuses the reproduction adapter. No separate training step.

## 1. Environment

Use the reproduction environment, then add the retriever:

```bash
PYTHON=python3.12 bash setup.sh
source .venv/bin/activate
pip install -r extension/requirements.txt
```

You need Qwen-7B-Chat and the adapter:

```bash
bash reproduction/scripts/00_download_model.sh
python reproduction/scripts/00_download_adapter.py
```

## 2. Training

None. The extension reuses `outputs/lte-lora-qwen-7b` from the reproduction. To train it, see `reproduction/README.md`.

## 3. Batch evaluation

Batch size `N` means the memory contains `N` edits. Each query retrieves the top-3 facts from that batch.

Smoke test:

```bash
python extension/eval_batch.py \
  --model models/Qwen-7B-Chat \
  --adapter outputs/lte-lora-qwen-7b \
  --data-dir third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json \
  --batch-sizes 1,10 \
  --k 3 \
  --max-queries 5 \
  --no-4bit \
  --output-dir extension/results/smoke
```

Full batch sweep:

```bash
bash extension/run_batch.sh \
  --batch-sizes 1,10,100,1000 \
  --k 3 \
  --max-queries 0 \
  --no-4bit
```

## 4. Sequential evaluation

At stream size `N`, the memory contains the first `N` edits in a shuffled stream.

Smoke test:

```bash
python extension/eval_sequential.py \
  --model models/Qwen-7B-Chat \
  --adapter outputs/lte-lora-qwen-7b \
  --data-dir third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json \
  --stream-sizes 1,10 \
  --k 3 \
  --max-queries 5 \
  --no-4bit \
  --output-dir extension/results/smoke_seq
```

Full sequential sweep:

```bash
bash extension/run_sequential.sh \
  --stream-sizes 1,10,100,500,1000 \
  --k 3 \
  --max-queries 200 \
  --no-4bit
```

## 5. Visual retrieval test

This prints the retrieved facts and the generated answer for one edit, plus a portability query and a locality query:

```bash
python extension/demo_retrieval.py \
  --model models/Qwen-7B-Chat \
  --adapter outputs/lte-lora-qwen-7b \
  --data-dir third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json \
  --index 0 \
  --bank-size 10 \
  --k 3 \
  --no-4bit
```

## Results

Full-test batch run, RTX 4090, bf16, `k=3`:

| Benchmark | N=1 | N=10 | N=100 | N=1000 |
|---|---:|---:|---:|---:|
| ZsRE edit | 99.68 | 99.65 | 99.65 | 99.49 |
| ZsRE port. | 80.00 | 80.20 | 75.38 | 70.47 |
| ZsRE loc. | 81.08 | 80.61 | 80.11 | 80.28 |
| Recent edit | 99.99 | 100.00 | 100.00 | 99.97 |
| Recent port. | 91.05 | 89.66 | 84.75 | 81.67 |
| Recent loc. | 88.82 | 87.90 | 87.44 | 86.55 |
| Counterfact edit | 99.60 | 99.45 | 99.37 | — |
| Counterfact port. | 86.55 | 81.31 | 69.64 | — |
| Counterfact loc. | 88.84 | 85.45 | 81.09 | — |

Full tables: `extension/results/summary.md`.

## Protocol

- Retriever: `sentence-transformers/multi-qa-mpnet-base-dot-v1` (420M)
- `k=3`
- Batch sizes: 1, 10, 100, 1000
- Sequential sizes: 1, 10, 100, 500, 1000
- Metrics: edit success, portability, locality, retrieval top-1/top-k

The paper uses LLaMA2 for the retrieval experiments. This extension runs the same protocol on Qwen-7B-Chat, so it is a protocol-level comparison, not a numerical replication.
