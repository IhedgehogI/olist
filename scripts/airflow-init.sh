#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
source scripts/host-env.sh
.venv-airflow/bin/airflow db migrate
if ! .venv-airflow/bin/airflow users list --output json | grep -q '"admin"'; then
  .venv-airflow/bin/airflow users create --username admin --firstname Local --lastname Admin --role Admin --email admin@localhost.local --password "$ADMIN_PASSWORD"
fi
bash scripts/start-service.sh airflow scheduler
