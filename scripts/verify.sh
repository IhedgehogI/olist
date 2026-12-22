#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
export DO_NOT_TRACK=1 FEAST_USAGE=False DBT_SEND_ANONYMOUS_USAGE_STATS=false DVC_NO_ANALYTICS=1
export AIRFLOW_HOME="$PWD/data/airflow" AIRFLOW__CORE__LOAD_EXAMPLES=False
export PATH="$PWD/.tools:$PWD/.venv/bin:$HOME/.local/bin:$PATH"
ruff check .
ruff format --check .
python -m compileall -q shop dags features scripts infra/bi
docker compose --profile '*' config -q
docker compose -f compose.yaml -f compose.local.yaml --profile obs config -q
for script in scripts/*.sh infra/bi/start.sh; do bash -n "$script"; done
helm lint infra/helm
helm template retail infra/helm | diff - infra/kubernetes.yaml
.venv-dvc/bin/dvc status olist.zip.dvc hillstrom.dvc
.venv-airflow/bin/python - <<'PY'
from airflow.models import DagBag
bag=DagBag(dag_folder="dags", include_examples=False)
assert not bag.import_errors, bag.import_errors
assert set(bag.dags)=={"retail_ingest","retail_train"}
for dag in bag.dags.values():
    dag.validate()
    print(dag.dag_id, dag.task_ids)
PY
(cd dbt && CH_PASSWORD=offline ../.venv-dbt/bin/dbt parse --profiles-dir .)
(cd features && PYTHONPATH=. ../.venv-feast/bin/python ../scripts/feast_local.py)
.venv/bin/python -m pytest -q
