"""Load required Gold marts and verify each staging table before the ClickHouse swap."""

import datetime
import os

import pandas as pd

from .common import GOLD

TABLES = (
    "daily",
    "price_history",
    "repeat_labels",
    "rfm",
    "monthly",
    "cohorts",
    "funnel",
    "events_daily",
    "feedback",
    "inventory",
    "audience",
    "campaign",
    "targeting",
    "risk",
)
TYPES = {
    "f": "Float64",
    "i": "Int64",
    "u": "UInt64",
    "b": "UInt8",
    "M": "DateTime64(3)",
    "O": "String",
}


def read_mart(name: str) -> pd.DataFrame:
    frame = pd.read_parquet(GOLD / f"{name}.parquet").drop(
        columns=["last", "first"], errors="ignore"
    )
    for column in frame.select_dtypes(include="object"):
        values = frame[column].dropna()
        if not values.empty and isinstance(values.iloc[0], datetime.date):
            frame[column] = pd.to_datetime(frame[column])
    return frame


def replace_table(client, name: str, frame: pd.DataFrame) -> None:
    target = f"retail.{name}"
    staging = f"{target}_next"
    schema = ", ".join(f"`{col}` Nullable({TYPES[frame[col].dtype.kind]})" for col in frame)
    client.command(f"DROP TABLE IF EXISTS {staging}")
    client.command(f"CREATE TABLE {staging} ({schema}) ENGINE=MergeTree ORDER BY tuple()")
    try:
        if not frame.empty:
            rows = frame.astype(object).where(pd.notna(frame), None).values.tolist()
            client.insert(staging, rows, column_names=frame.columns.tolist())
        count = client.query(f"SELECT count() FROM {staging}").first_row[0]
        if count != len(frame):
            raise ValueError(f"{staging} expected {len(frame)} rows, found {count}")
        client.command(f"CREATE TABLE IF NOT EXISTS {target} AS {staging}")
        client.command(f"EXCHANGE TABLES {target} AND {staging}")
    finally:
        client.command(f"DROP TABLE IF EXISTS {staging}")


def run():
    missing = [name for name in TABLES if not (GOLD / f"{name}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Gold marts: {', '.join(missing)}")

    import clickhouse_connect

    client = clickhouse_connect.get_client(
        host=os.getenv("CH_HOST", "clickhouse"),
        port=int(os.getenv("CH_PORT", "8123")),
        username="retail",
        password=os.environ["CH_PASSWORD"],
    )
    try:
        client.command("CREATE DATABASE IF NOT EXISTS retail ENGINE=Atomic")
        for name in TABLES:
            replace_table(client, name, read_mart(name))
    finally:
        client.close()


if __name__ == "__main__":
    run()
