# LTE-LoRA: reproduction and retrieval extension

Two tracks, one repository:

- `reproduction/` — 1-epoch LTE-LoRA on Qwen-7B-Chat.
- `extension/` — batch and sequential retrieval editing on top of the same adapter.


## Setup (both tracks)

```bash
PYTHON=python3.12 bash setup.sh
source .venv/bin/activate
```

`setup.sh` does three things:

1. Creates `.venv` with Python 3.12.
2. Installs `requirements.txt` (PyTorch CUDA 12.8, Transformers, PEFT, etc.).
3. Runs `reproduction/scripts/00_check_env.py`, which checks CUDA, GPU capability, package versions, a matmul benchmark, and a small training step.

It does **not** download the model, data, or adapter.

## Track A — reproduce the paper

### A1. Download model, data, and test JSONs

```bash
bash reproduction/scripts/00_download_model.sh
python reproduction/scripts/01_prepare_data.py
git clone --depth 1 https://github.com/YJiangcm/LTE.git third_party/LTE
```

### A2. Train the adapter from scratch

Smoke test:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python reproduction/scripts/02_train_lora.py \
  --train-file data/processed/train_all.jsonl \
  --max-samples 8 --epochs 1 --max-len 1024 \
  --batch-size 1 --grad-accum 1 \
  --no-4bit --optim adamw_torch --num-workers 2 \
  --save-steps 1000 --output-dir outputs/smoke
```

Full 1-epoch run used for the reported results:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python reproduction/scripts/02_train_lora.py \
  --train-file data/processed/train_all.jsonl \
  --epochs 1 --max-len 2048 \
  --batch-size 2 --grad-accum 64 \
  --no-4bit --optim adamw_torch --num-workers 4 \
  --save-steps 50 \
  --output-dir outputs/lte-lora-qwen-7b
```

The adapter is written to `outputs/lte-lora-qwen-7b/`.

### A3. Evaluate using an existing adapter

No training needed. Download the released adapter if you do not have one:

```bash
python reproduction/scripts/00_download_adapter.py
```

Evaluate one benchmark:

```bash
python reproduction/scripts/03_eval_lte.py \
  --model models/Qwen-7B-Chat \
  --adapter outputs/lte-lora-qwen-7b \
  --data-dir third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json \
  --max-samples 200 \
  --no-4bit \
  --output reproduction/results/eval/zsre_200.json
```

Evaluate all four benchmarks:

```bash
for spec in \
  "zsre third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json" \
  "wikibio third_party/LTE/EasyEdit/data/knowedit/WikiBio/wikibio-test-all.json" \
  "recent third_party/LTE/EasyEdit/data/knowedit/wiki_recent/recent_test.json" \
  "counterfact third_party/LTE/EasyEdit/data/knowedit/wiki_counterfact/test_cf.json"; do
  set -- $spec
  python reproduction/scripts/03_eval_lte.py \
    --model models/Qwen-7B-Chat \
    --adapter outputs/lte-lora-qwen-7b \
    --data-dir "$2" \
    --max-samples 200 \
    --no-4bit \
    --output "reproduction/results/eval/$1_200.json"
done
```

### A4. Visual prompt test

This generates real text, not token-level scores. It prints one edit, one portability query, and one locality query:

```bash
python reproduction/scripts/05_demo.py \
  --model models/Qwen-7B-Chat \
  --adapter outputs/lte-lora-qwen-7b \
  --data-dir third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json \
  --index 0 \
  --no-4bit
```

## Track B — retrieval extension

### B1. Setup

Use the same environment, then add the retriever:

```bash
pip install -r extension/requirements.txt
```


### B2. Evaluate batch and sequential editing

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

Full sequential sweep:

```bash
bash extension/run_sequential.sh \
  --stream-sizes 1,10,100,500,1000 \
  --k 3 \
  --max-queries 200 \
  --no-4bit
```

### B3. Visual retrieval test

This shows the retrieved top-3 facts and the generated answer for one edit, plus a portability and locality query:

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
