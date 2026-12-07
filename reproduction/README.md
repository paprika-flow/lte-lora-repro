# Reproduction: LTE-LoRA on Qwen-7B-Chat

This directory reproduces the alignment phase and single-edit evaluation of [Learning to Edit](https://aclanthology.org/2024.acl-long.258/).

The authors' repository is not vendored. Scripts download the data/test JSONs and implement the training and evaluation logic locally.

## 1. Environment

```bash
PYTHON=python3.12 bash setup.sh
source .venv/bin/activate
```

`setup.sh` creates `.venv`, installs `requirements.txt`, and runs `00_check_env.py` (CUDA, GPU, versions, matmul, training step). It does not download model/data.

Download Qwen-7B-Chat:

```bash
bash reproduction/scripts/00_download_model.sh
```

Download the 60k LTE data and build the splits:

```bash
python reproduction/scripts/01_prepare_data.py
```

Download the KnowEdit test JSONs:

```bash
mkdir -p third_party
git clone --depth 1 https://github.com/YJiangcm/LTE.git third_party/LTE
```

## 2. Training

### Smoke test

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python reproduction/scripts/02_train_lora.py \
  --train-file data/processed/train_all.jsonl \
  --max-samples 8 --epochs 1 --max-len 1024 \
  --batch-size 1 --grad-accum 1 \
  --no-4bit --optim adamw_torch --num-workers 2 \
  --save-steps 1000 --output-dir outputs/smoke
```

### Full 1-epoch run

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

The paper uses 3 epochs. Add `--epochs 3` to run the longer schedule.

## 3. Evaluate with the trained adapter

No training needed. Use a local adapter:

```bash
python reproduction/scripts/03_eval_lte.py \
  --model models/Qwen-7B-Chat \
  --adapter outputs/lte-lora-qwen-7b \
  --data-dir third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json \
  --max-samples 200 \
  --no-4bit \
  --output reproduction/results/eval/zsre_200.json
```

Or download the released adapter first:

```bash
python reproduction/scripts/00_download_adapter.py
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

Build the comparison table:

```bash
python reproduction/scripts/04_make_tables.py \
  --results-dir reproduction/results/eval \
  --out reproduction/results/comparison.md
```

## 4. Visual prompt test

This generates actual text for one real record: direct edit, portability query, locality query.

```bash
python reproduction/scripts/05_demo.py \
  --model models/Qwen-7B-Chat \
  --adapter outputs/lte-lora-qwen-7b \
  --data-dir third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json \
  --index 0 \
  --no-4bit
```

Change `--index` to inspect another record.

## Results

| Benchmark | Edit | Port. | Loc. |
|---|---:|---:|---:|
| ZsRE | 99.25 | 75.76 | 80.37 |
| WikiBio | 99.84 | — | 70.95 |
| WikiData_recent | 100.00 | 86.85 | 86.94 |
| WikiData_counterfact | 100.00 | 81.51 | 87.45 |
| **Average** | **99.77** | **81.37** | **81.43** |

Paper averages: 99.59 / 84.30 / 81.90.

Raw outputs: `reproduction/results/eval/`. Comparison: `reproduction/results/comparison.md`.

## Adapter

The released 1-epoch adapter is 547 MB:

```text
https://huggingface.co/humusdealer/lte-lora-qwen7b
```

Base model: `Qwen/Qwen-7B-Chat`.

## Limits

- 1 epoch, not 3.
- First 200 examples per benchmark, not full test sets.
- No fluency or general-task evaluation.
- Baselines are not rerun.
- Token-level evaluation, not free-form generation.
