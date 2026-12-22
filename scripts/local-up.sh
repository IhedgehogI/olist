#!/usr/bin/env bash
# Local NVIDIA host with user systemd and loopback-only Docker infrastructure.
set -euo pipefail
cd "$(dirname "$0")"/..
bash scripts/env.sh
source scripts/host-env.sh
if ! test -f data/registry/state.json; then
    bash scripts/demo.sh
fi
docker compose -f compose.yaml -f compose.local.yaml --profile obs up -d --no-deps \
    postgres clickhouse minio kafka connect prometheus grafana loki vector
mkdir -p data/redis
if ! redis-cli -p 16379 ping >/dev/null 2>&1; then
    redis-server --bind 127.0.0.1 --port 16379 --daemonize yes --dir "$PWD/data/redis" \
        --pidfile "$PWD/data/redis/redis.pid" --logfile "$PWD/data/redis/redis.log"
fi
test "$(redis-cli -p 16379 --raw CONFIG GET dir | tail -1)" = "$PWD/data/redis"
python -m shop.init_services
bash scripts/start-service.sh api grpc consumer mlflow
curl -fsS --retry 30 --retry-delay 2 --retry-connrefused "$API_URL/ready"
python -m shop.stream generate
python -m shop.stream sync
python -m shop.warehouse
(cd dbt && ../.venv-dbt/bin/dbt build --profiles-dir . && ../.venv-dbt/bin/dbt docs generate --profiles-dir .)
(cd features && PYTHONPATH=. ../.venv-feast/bin/python ../scripts/feast_local.py)
if ! systemctl --user is-active --quiet olist-superset; then bash scripts/bi-init.sh; fi
if ! systemctl --user is-active --quiet olist-airflow; then bash scripts/airflow-init.sh; fi
bash scripts/start-service.sh scheduler
PYTHONPATH=. python scripts/check_live.py
PYTHONPATH=. python scripts/reconcile.py
