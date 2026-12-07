#!/usr/bin/env bash
# Download Qwen-7B-Chat into models/. Safe to re-run; resumes partial files.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"

mkdir -p models logs
HF_HUB_ENABLE_HF_TRANSFER=1 .venv/bin/hf download Qwen/Qwen-7B-Chat \
  --local-dir models/Qwen-7B-Chat

# Qwen-1.0's chat_stream() imports transformers_stream_generator, whose 0.0.4
# release is incompatible with transformers 4.57. We never call chat_stream,
# so neutralise the import (checked by transformers' dynamic-module loader).
.venv/bin/python - <<'PY'
from pathlib import Path
p = Path("models/Qwen-7B-Chat/modeling_qwen.py")
s = p.read_text()
old = "from transformers_stream_generator.main import NewGenerationMixin, StreamGenerationConfig"
new = 'raise NotImplementedError("streaming generation disabled; transformers_stream_generator is incompatible with transformers 4.57")'
if old in s:
    p.write_text(s.replace(old, new))
    print("patched", p)
else:
    print("already patched or pattern missing:", p)
PY
