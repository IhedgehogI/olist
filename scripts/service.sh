#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
source scripts/host-env.sh
case "$1" in
    api) exec uvicorn shop.api:app --host 127.0.0.1 --port 8000 --no-access-log ;;
    grpc) exec python -m shop.grpc_server ;;
    mlflow) exec mlflow ui --backend-store-uri "sqlite:///$PWD/data/tracking.sqlite" --host 127.0.0.1 --port 5000 --workers 1 ;;
    scheduler) exec .venv-airflow/bin/airflow scheduler --skip-serve-logs ;;
    airflow) exec .venv-airflow/bin/airflow webserver --hostname 127.0.0.1 --port 8080 --workers 1 ;;
    consumer) if ! curl -fsS "$S3_ENDPOINT/minio/health/live" >/dev/null; then unset S3_ENDPOINT; fi; exec python -m shop.stream consume ;;
    superset) export FLASK_APP=superset; exec .venv-bi/bin/superset run -h 127.0.0.1 -p 8088 --no-reload ;;
    *) exit 2 ;;
esac
