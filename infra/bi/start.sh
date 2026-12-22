#!/usr/bin/env bash
set -eu
superset db upgrade
superset fab create-admin --username admin --firstname Local --lastname Admin --email local@localhost.local --password "$ADMIN_PASSWORD"
superset init
python /opt/bi/bootstrap.py
exec superset run -h 0.0.0.0 -p 8088
