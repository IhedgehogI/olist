SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
export PATH := $(CURDIR)/.tools:$(CURDIR)/.venv/bin:$(HOME)/.local/bin:$(PATH)
export PYTHONPATH := $(CURDIR)
export DO_NOT_TRACK := 1
export OMP_NUM_THREADS := 3
export OPENBLAS_NUM_THREADS := 2
export MKL_NUM_THREADS := 2

.PHONY: help setup up down status check live lint test unit report load openapi
help: ## Список команд. По умолчанию ничего не запускается
	@awk 'BEGIN {FS = ": ## "} /^[a-z]+: ## / {printf "make %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Установить окружения и загрузить исходные архивы
	bash scripts/setup.sh
	bash scripts/setup-tools.sh

up: ## Запустить локальные службы и проверить данные
	bash scripts/local-up.sh

down: ## Остановить службы с сохранением данных
	bash scripts/local-down.sh

status: ## Проверить доступность служб и версии моделей
	@source scripts/host-env.sh && python scripts/status.py

lint: ## Проверить форматирование и код
	ruff check .
	ruff format --check .
	@for script in scripts/*.sh infra/bi/start.sh; do bash -n "$$script"; done

unit: ## Изолированные тесты без обучения и запущенных служб
	.venv/bin/python -m pytest -q -m 'not e2e and not gpu'

test: ## Полный Pytest на готовом стенде с GPU
	.venv/bin/python -m pytest -q

check: ## Проверить код, DAG, Compose, Helm, DVC, dbt, Feast и Pytest
	bash scripts/verify.sh

live: ## Сверить API, gRPC, обработку повторов, MinIO и ClickHouse
	@source scripts/host-env.sh && python scripts/check_live.py && python scripts/check_events.py && python scripts/reconcile.py

report: ## Пересобрать отчёт по готовым метрикам
	.venv/bin/python -m shop.report

load: ## Прогнать 20 секунд Locust на отдельном локальном API
	bash scripts/load.sh

openapi: ## Обновить контракт API с примером Olist
	.venv/bin/python -c 'from shop.api import app; from shop.common import write; write("docs/openapi.json",app.openapi())'
