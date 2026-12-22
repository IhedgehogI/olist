#!/usr/bin/env bash
# Stop only services created by this project, keeping all volumes and snapshots.
set -euo pipefail
cd "$(dirname "$0")"/..
for name in scheduler airflow superset consumer api grpc mlflow; do
    if systemctl --user is-active --quiet "olist-$name"; then
        systemctl --user stop "olist-$name"
    fi
done
if [[ -e data/redis/redis.pid ]] && [[ "$(redis-cli -p 16379 --raw CONFIG GET dir | tail -1)" == "$PWD/data/redis" ]]; then
    redis-cli -p 16379 shutdown save
fi
docker compose -f compose.yaml -f compose.local.yaml --profile obs stop
