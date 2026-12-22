#!/usr/bin/env bash
# Isolated loopback test. Discard test events without touching the demo ledger.
set -euo pipefail
cd "$(dirname "$0")"/..
unset PG_DSN REDIS_URL API_URL S3_ENDPOINT MLFLOW_TRACKING_URI
.venv/bin/python -c 'import json,itertools;from shop.stream import order_events;from pathlib import Path;Path("data/load_sample.json").write_text(json.dumps(list(itertools.islice(order_events(),500))))'
temp="$(mktemp -d)"
ln -s "$PWD/data/registry" "$temp/registry"
.venv/bin/python - <<'PYTHON'
import pandas as pd
from shop.contracts import FEATURES
pd.read_parquet("data/gold/risk.parquet",columns=FEATURES).head(500).to_json("data/load_features.json",orient="records")
PYTHON
port="$(.venv/bin/python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")"
export DATA_DIR="$temp"
.venv/bin/python -m uvicorn shop.api:app --host 127.0.0.1 --port "$port" >"$temp/server.log" 2>&1 &
pid=$!
cleanup() {
    kill "$pid" 2>/dev/null || true
    wait "$pid" || true
    rm -r -- "$temp"
}
trap cleanup EXIT
curl -sf --retry 12 --retry-connrefused --retry-delay 1 "http://127.0.0.1:$port/ready"
# Warm the CUDA context before measuring steady-state latency.
.venv/bin/python - "$port" <<'PYTHON'
import json, sys
from pathlib import Path
import httpx
sample=json.loads(Path("data/load_features.json").read_text())[0]
httpx.post(f"http://127.0.0.1:{sys.argv[1]}/score",json=sample,timeout=60).raise_for_status()
PYTHON
.venv-load/bin/locust --host "http://127.0.0.1:$port" -f scripts/locustfile.py --headless -u 12 -r 4 -t 20s --csv reports/load --only-summary
