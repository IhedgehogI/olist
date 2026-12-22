#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"/..
if [[ ! -f .env ]]; then
    umask 077
    for v in PG_PASSWORD CH_PASSWORD S3_PASSWORD GRAFANA_PASSWORD SUPERSET_SECRET_KEY ADMIN_PASSWORD; do
        printf '%s=%s\n' "$v" "$(openssl rand -hex 32)"
    done >.env
fi
