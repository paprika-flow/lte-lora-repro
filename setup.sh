#!/usr/bin/env bash
# Full environment for training/evaluation on the GPU host.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3.12}
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python 3.12 is required. Set PYTHON=/path/to/python3.12 and rerun." >&2
  exit 1
fi

"$PYTHON" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python reproduction/scripts/00_check_env.py
