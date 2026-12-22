"""Daily ingestion and sequential GPU training share one local working directory."""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.models.baseoperator import chain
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
        start_date=datetime(2024, 1, 1, tzinfo=UTC),
        max_active_runs=1,
        default_args=defaults,
    )


ROOT = str(Path(__file__).resolve().parents[1])


def stage(name: str, module: str | None = None) -> BashOperator:
    """Delegate multi-command tasks to the same scripts used by local startup."""
    command = f"python -m shop.{module}" if module else f"bash scripts/stage.sh {name}"
    return BashOperator(task_id=name, bash_command=command, cwd=ROOT)


with dag("retail_ingest", "0 2 * * *") as ingest:
    chain(
        stage("snapshot"),
        stage("events"),
        stage("quality", "quality"),
        TriggerDagRunOperator(task_id="train", trigger_dag_id="retail_train"),
    )


with dag("retail_train", None) as train:
    chain(
        stage("churn", "churn"),
        stage("feast"),
        stage("repeat", "feedback"),
        stage("uplift", "experiment"),
        stage("demand", "demand"),
        stage("rank", "recommend"),
        stage("monitor", "drift"),
        stage("release"),
        stage("report", "report"),
        stage("publish"),
    )
