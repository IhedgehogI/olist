"""Check the local installation without modifying application state."""

import json
import os
import sqlite3
from pathlib import Path

import httpx
from redis import Redis

from shop.common import OUT, ROOT, write


def query(path, sql):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        return conn.execute(sql).fetchall()


def get(port, path, **kwargs):
    url = f"http://127.0.0.1:{port}{path}"
    return httpx.get(url, timeout=20, **kwargs).raise_for_status()


def main():
    api = get(8000, "/ready").json()["version"]
    assert get(8080, "/health").json()["scheduler"]["status"] == "healthy"
    get(8088, "/health")
    get(5000, "/health")
    get(19000, "/minio/health/live")
    assert get(18123, "/ping").text.strip() == "Ok."
    get(3100, "/ready")
    assert "offers" in get(3100, "/loki/api/v1/label/app/values").json()["data"]
    assert Redis.from_url(os.environ["REDIS_URL"]).ping()
    targets = get(9090, "/api/v1/targets").json()["data"]["activeTargets"]
    assert any(t["labels"]["job"] == "offers" and t["health"] == "up" for t in targets)
    grafana = get(
        3001, "/api/dashboards/uid/retail", auth=("admin", os.environ["GRAFANA_PASSWORD"])
    ).json()
    assert grafana["dashboard"]["panels"]
    assert get(18083, "/connectors/events/status").json()["tasks"][0]["state"] == "RUNNING"
    alias = query(
        ROOT / "tracking.sqlite",
        "select version from registered_model_aliases where alias='champion' and name='OlistOffers'",
    )[0][0]
    state = json.loads((ROOT / "registry/state.json").read_text())
    assert state["champion"] == api and str(alias) == str(state["mlflow"][api])
    bi = Path(os.environ["SUPERSET_HOME"]) / "superset.db"
    dashboards = dict(
        query(
            bi,
            """select d.slug,count(*) from dashboards d join dashboard_slices s on d.id=s.dashboard_id group by d.slug""",
        )
    )
    assert all(dashboards[k] == 4 for k in ["commerce", "campaign", "demand", "trends"])
    runs = query(
        ROOT / "airflow/airflow.db",
        """select dag_id, state, start_date, end_date
           from dag_run where id in (select max(id) from dag_run group by dag_id)""",
    )
    checks = dict(
        rest_version=api,
        mlflow_version=alias,
        superset_charts=dashboards,
        grafana_panels=len(grafana["dashboard"]["panels"]),
        healthy=[
            "API",
            "MLflow",
            "Airflow scheduler",
            "Superset",
            "MinIO",
            "ClickHouse",
            "Redis",
            "Debezium",
            "Loki",
            "Prometheus",
            "Grafana",
        ],
        last_dag_runs=[
            dict(dag=dag, state=status, start_utc=start, end_utc=end)
            for dag, status, start, end in runs
        ],
    )
    write(OUT / "services.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
