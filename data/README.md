# Data

No raw data is committed to this repository.

## Training data

Run:

```bash
python reproduction/scripts/01_prepare_data.py
```

This downloads the authors' 60k LTE alignment set from Hugging Face and writes:

```text
data/processed/train.jsonl
data/processed/val.jsonl
data/processed/train_all.jsonl
```

The final reproduction uses `train_all.jsonl` (all 60,000 examples).

## Test data

The KnowEdit test JSONs come from the authors' LTE repository:

```bash
git clone --depth 1 https://github.com/YJiangcm/LTE.git third_party/LTE
```

Expected paths:

```text
third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json
third_party/LTE/EasyEdit/data/knowedit/WikiBio/wikibio-test-all.json
third_party/LTE/EasyEdit/data/knowedit/wiki_recent/recent_test.json
third_party/LTE/EasyEdit/data/knowedit/wiki_counterfact/test_cf.json
```

`third_party/` is gitignored.
