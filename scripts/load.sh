#!/usr/bin/env bash
# Run against a private ledger, even from a shell configured for live services.
set -euo pipefail
cd "$(dirname "$0")"/..
unset PG_DSN REDIS_URL API_URL S3_ENDPOINT MLFLOW_TRACKING_URI DATA_DIR
exec .venv/bin/python -m scripts.load
