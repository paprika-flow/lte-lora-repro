#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-models/Qwen-7B-Chat}
ADAPTER=${ADAPTER:-outputs/lte-lora-qwen-7b}
OUT=${OUT:-extension/results/sequential}
for data in \
  third_party/LTE/EasyEdit/data/knowedit/ZsRE/ZsRE-test-all.json \
  third_party/LTE/EasyEdit/data/knowedit/WikiBio/wikibio-test-all.json \
  third_party/LTE/EasyEdit/data/knowedit/wiki_recent/recent_test.json \
  third_party/LTE/EasyEdit/data/knowedit/wiki_counterfact/test_cf.json; do
  python extension/eval_sequential.py \
    --model "$MODEL" --adapter "$ADAPTER" \
    --data-dir "$data" --output-dir "$OUT" "$@"
done
