#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
export PATH="$PWD/.tools:$PWD/.venv-bootstrap/bin:$PWD/.venv/bin:$PATH"
export UV_HTTP_TIMEOUT=1200
mkdir -p .tools
for tool in airflow dbt dvc feast load bi; do
    if ! test -x ".venv-$tool/bin/python"; then
        uv venv --python 3.11 ".venv-$tool"
    fi
    uv pip install --python ".venv-$tool/bin/python" -r "locks/$tool.txt"
    uv pip check --python ".venv-$tool/bin/python"
done
uv pip install --python .venv/bin/python ruff==0.17.4
if ! test -x .tools/helm; then
    file=.tools/helm.tar.gz
    curl -fsSL --retry 3 https://get.helm.sh/helm-v3.17.3-linux-amd64.tar.gz -o "$file"
    echo "ee88b3c851ae6466a3de507f7be73fe94d54cbf2987cbaa3d1a3832ea331f2cd  $file" | sha256sum -c
    tar xzf "$file" --strip-components=1 -C .tools linux-amd64/helm
    rm "$file"
fi
.venv-dvc/bin/dvc commit -f olist.zip.dvc hillstrom.dvc
