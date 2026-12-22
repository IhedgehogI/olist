#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
source .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 DO_NOT_TRACK=1
export EVIDENTLY=1
export FEAST_USAGE=False DBT_SEND_ANONYMOUS_USAGE_STATS=false
unset MLFLOW_TRACKING_URI PG_DSN REDIS_URL API_URL S3_ENDPOINT ALERT_URL
if [[ ${1:-} != --resume-release ]]; then
  for stage in lake quality churn experiment demand recommend drift feast_export; do
    echo "Running $stage"
    python -m "shop.$stage"
  done
fi
python -m shop.stream generate
python -m shop.spark
python -m shop.feedback
MLFLOW_TRACKING_URI="sqlite:///$PWD/data/tracking.sqlite" python -m shop.registry
python -m shop.report
python -m pytest -q
