"""Exercise Feast locally via SQLite. Compose uses the Redis configuration."""

import os
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlparse

os.environ["FEAST_USAGE"] = "False"
import pandas as pd
from customer import profile, user
from feast import FeatureStore
from feast.repo_config import RepoConfig


def main():
    redis_url = os.getenv("REDIS_URL")
    if redis_url:
        endpoint = urlparse(redis_url)
        if not endpoint.hostname or endpoint.path not in ("", "/", "/0"):
            raise ValueError("Local Feast requires a Redis host on database 0")
        online = {
            "type": "redis",
            "connection_string": f"{endpoint.hostname}:{endpoint.port or 6379}",
        }
    else:
        online = {"type": "sqlite", "path": "../data/online.db"}
    cfg = RepoConfig(
        project="retail",
        provider="local",
        registry="../data/feast.redis.db" if redis_url else "../data/feast.local.db",
        entity_key_serialization_version=3,
        online_store=online,
        offline_store={"type": "file"},
    )
    cfg.repo_path = Path.cwd()
    store = FeatureStore(config=cfg)
    store.apply([user, profile])
    data = pd.read_parquet(Path("../data/gold/feast.parquet"))
    start = data.event_timestamp.min().to_pydatetime()
    end = data.event_timestamp.max().to_pydatetime()
    store.materialize(start - timedelta(seconds=1), end + timedelta(seconds=1))
    current = data[data.event_timestamp == end].iloc[0]
    values = store.get_online_features(
        features=["customer_history:frequency", "customer_history:monetary"],
        entity_rows=[{"uid": current.uid}],
    ).to_dict()
    assert values["frequency"][0] == current.frequency
    assert abs(values["monetary"][0] - current.monetary) < 0.001
    print("Feast online lookup matched the latest offline snapshot")


if __name__ == "__main__":
    main()
