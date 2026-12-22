#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
for name in "$@"; do
  if ! systemctl --user is-active --quiet "olist-$name"; then
    systemd-run --user --unit="olist-$name" --collect -p "WorkingDirectory=$PWD" -p Restart=on-failure -p RestartSec=15 "$PWD/scripts/service.sh" "$name"
  fi
done
