"""Exercise rollback and restore against the loopback registry in a maintenance window."""

import os
from pathlib import Path

import httpx
import mlflow
import pandas as pd

from shop.common import GOLD, OUT, write
from shop.registry import read_state, rollback


def validate(client, expected):
    state = read_state()
    assert state["champion"] == expected
    version = client.get_model_version_by_alias("OlistOffers", "champion").version
    assert str(state["mlflow"][expected]) == str(version)
    row = pd.read_parquet(GOLD / "risk.parquet").iloc[0]
    api = httpx.get("http://127.0.0.1:8000/offers/" + row.uid, timeout=30).raise_for_status().json()
    assert api["version"] == expected
    model = mlflow.pyfunc.load_model("models:/OlistOffers@champion")
    result = model.predict(pd.DataFrame({"uid": [row.uid]})).iloc[0]
    assert abs(api["risk"] - result.risk) < 1e-6 and api["products"] == list(result.products)
    return version


if __name__ == "__main__":
    if os.getenv("MLFLOW_TRACKING_URI") != f"sqlite:///{Path.cwd()}/data/tracking.sqlite":
        raise ValueError("This smoke test requires the local tracking DB")
    start = read_state()
    if not start.get("previous"):
        raise ValueError("Two registered versions are required")
    client = mlflow.MlflowClient()
    current = validate(client, start["champion"])
    try:
        rollback()
        prior = validate(client, start["previous"])
    finally:
        if read_state()["champion"] == start["previous"]:
            rollback()
    restored = validate(client, start["champion"])
    assert restored == current and start == read_state()
    write(
        OUT / "rollback.json",
        dict(initial=current, rollback=prior, restored=restored, api_mlflow_match=True),
    )
