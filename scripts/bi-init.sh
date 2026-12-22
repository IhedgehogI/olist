#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
source scripts/host-env.sh
mkdir -p "$SUPERSET_HOME"
export PATH="$PWD/.venv-bi/bin:$PATH" FLASK_APP=superset
superset db upgrade
if ! superset fab list-users | grep -Fq 'username:admin'; then
    superset fab create-admin --username admin --firstname Local --lastname Admin --email local@localhost.local --password "$ADMIN_PASSWORD"
fi
superset init
python infra/bi/bootstrap.py
bash scripts/start-service.sh superset
