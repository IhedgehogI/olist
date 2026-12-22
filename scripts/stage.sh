#!/usr/bin/env bash
# Each Airflow task runs one stage. Keep the host and container paths here.
set -euo pipefail
cd "$(dirname "$0")"/..

if [[ ${OLIST_HOST_MODE:-0} == 1 ]]; then
    source scripts/host-env.sh
    dbt="$PWD/.venv-dbt/bin/dbt"
else
    dbt=/opt/dbt/bin/dbt
fi

case "${1:?Expected a pipeline stage}" in
    snapshot)
        bash scripts/download.sh
        python -m shop.lake
        ;;
    events)
        if ! compgen -G 'data/bronze/events/day=*/*.parquet' >/dev/null; then
            API_URL='' python -m shop.stream generate
        fi
        python -m shop.spark
        ;;
    feast)
        python -m shop.feast_export
        cd features
        if [[ ${OLIST_HOST_MODE:-0} == 1 ]]; then
            PYTHONPATH=. ../.venv-feast/bin/python ../scripts/feast_local.py
        else
            /opt/feast/bin/feast apply
            /opt/feast/bin/feast materialize-incremental "${ASOF:-2018-08-01}T00:00:01"
        fi
        ;;
    release)
        export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-sqlite:///$PWD/data/tracking.sqlite}"
        python -m shop.registry
        ;;
    publish)
        python -m shop.stream sync
        python -m shop.warehouse
        cd dbt
        "$dbt" build --profiles-dir .
        "$dbt" docs generate --profiles-dir .
        ;;
    *)
        printf 'Unknown stage %s\n' "$1" >&2
        exit 2
        ;;
esac
