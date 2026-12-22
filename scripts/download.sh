#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p data/raw
digest=967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784
if ! echo "$digest  data/olist.zip" | sha256sum --check --status; then
  curl -fLsS --retry 3 https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce -o data/olist.part
  echo "$digest  data/olist.part" | sha256sum -c
  mv data/olist.{part,zip}
fi
unzip -qo data/olist.zip -d data/raw
hill=bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f
if ! echo "$hill  data/hillstrom.csv.gz" | sha256sum --check --status; then
    curl -fsSL --retry 3 https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz -o data/hillstrom.part
    echo "$hill  data/hillstrom.part" | sha256sum -c
    mv data/hillstrom.{part,csv.gz}
fi
