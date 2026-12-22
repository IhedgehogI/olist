import os
import shlex
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator


def alert(ctx):
    if os.getenv("ALERT_URL"):
        import requests

        requests.post(
            os.environ["ALERT_URL"],
            json={"failed": ctx["task_instance"].task_id, "run": ctx["run_id"]},
            timeout=5,
        )


defaults = {"retries": 2, "retry_delay": timedelta(minutes=4), "on_failure_callback": alert}


def dag(name, schedule):
    return DAG(
        name,
        schedule=schedule,
        catchup=False,
        start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        max_active_runs=1,
        default_args=defaults,
    )


def task(name, cmd):
    root = shlex.quote(str(Path(__file__).resolve().parents[1]))
    if os.getenv("OLIST_HOST_MODE"):
        cmd = cmd.replace("/opt/feast/bin/feast", "../.venv-feast/bin/feast").replace(
            "/opt/dbt/bin/dbt", "../.venv-dbt/bin/dbt"
        )
        if name == "release":
            cmd = 'MLFLOW_TRACKING_URI="sqlite:///$PWD/data/tracking.sqlite" ' + cmd
        if name == "feast":
            cmd = "python -m shop.feast_export && cd features && PYTHONPATH=. ../.venv-feast/bin/python ../scripts/feast_local.py"
        cmd = "source scripts/host-env.sh; " + cmd
    return BashOperator(task_id=name, bash_command=f"set -euo pipefail; cd {root}; " + cmd)


with dag("retail_ingest", "0 2 * * *") as ingest:
    (
        task("snapshot", "bash scripts/download.sh && python -m shop.lake")
        >> task(
            "events",
            "if ! test -d data/bronze/events; then API_URL= python -m shop.stream generate; fi; python -m shop.spark",
        )
        >> task("quality", "python -m shop.quality")
        >> TriggerDagRunOperator(
            task_id="train", trigger_dag_id="retail_train", wait_for_completion=False
        )
    )
with dag("retail_train", None) as train:
    churn = task("churn", "python -m shop.churn")
    feast = task(
        "feast",
        'python -m shop.feast_export && cd features && /opt/feast/bin/feast apply && /opt/feast/bin/feast materialize-incremental "${ASOF:-2018-08-01}T00:00:01"',
    )
    release = task("release", "python -m shop.registry")
    (
        churn
        >> feast
        >> task("repeat", "python -m shop.feedback")
        >> task("uplift", "python -m shop.experiment")
        >> task("demand", "python -m shop.demand")
        >> task("rank", "python -m shop.recommend")
        >> task("monitor", "python -m shop.drift")
        >> release
    )
    (
        release
        >> task("report", "python -m shop.report")
        >> task(
            "publish",
            "python -m shop.stream sync && python -m shop.warehouse && cd dbt && /opt/dbt/bin/dbt build --profiles-dir . && /opt/dbt/bin/dbt docs generate --profiles-dir .",
        )
    )
