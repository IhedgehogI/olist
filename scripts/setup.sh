#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
export UV_HTTP_TIMEOUT=1200 PATH="$PWD/.tools:$PWD/.venv-bootstrap/bin:$PATH"
bash scripts/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
if ! command -v uv >/dev/null; then
    python3 -m venv .venv-bootstrap
    .venv-bootstrap/bin/python -m pip install uv
    export PATH="$PWD/.venv-bootstrap/bin:$PATH"
fi
if [[ ! -f .venv/bin/python ]]; then uv venv --python 3.11 .venv; fi
uv pip install --python .venv/bin/python -r requirements.lock
.venv/bin/python -c "from shop.common import gpu;import torch,faiss;print(torch.cuda.get_device_name(gpu()));assert faiss.get_num_gpus()>0"
bash scripts/download.sh
