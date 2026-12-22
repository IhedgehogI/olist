"""Exercise Feast locally via SQLite. Compose uses the Redis configuration."""

import os
from datetime import timedelta
from pathlib import Path

os.environ["FEAST_USAGE"] = "False"
import pandas as pd
from customer import profile, user
from feast import FeatureStore
from feast.repo_config import RepoConfig


def main():
    cfg = RepoConfig(
        project="retail",
        provider="local",
        registry="../data/feast.local.db",
        entity_key_serialization_version=3,
        online_store={"type": "sqlite", "path": "../data/online.db"},
        offline_store={"type": "file"},
    )
    if os.getenv("REDIS_URL"):
        cfg = RepoConfig(
            project="retail",
            provider="local",
            registry="../data/feast.redis.db",
            entity_key_serialization_version=3,
            online_store={"type": "redis", "connection_string": "127.0.0.1:16379"},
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
