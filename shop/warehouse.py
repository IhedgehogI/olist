import os

import pandas as pd

from .common import GOLD


def run():
    import clickhouse_connect

    ch = clickhouse_connect.get_client(
        host=os.getenv("CH_HOST", "clickhouse"),
        port=int(os.getenv("CH_PORT", "8123")),
        username="retail",
        password=os.environ["CH_PASSWORD"],
    )
    ch.command("CREATE DATABASE IF NOT EXISTS retail ENGINE=Atomic")
    for name in [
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
    ]:
        path = GOLD / f"{name}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        types = {
            "f": "Float64",
            "i": "Int64",
            "u": "UInt64",
            "b": "UInt8",
            "M": "DateTime64(3)",
            "O": "String",
        }
        df = df.drop(columns=["last", "first"], errors="ignore")
        for col in df.columns:
            if df[col].dtype.kind == "O" and not df[col].dropna().empty:
                import datetime

                if isinstance(df[col].dropna().iloc[0], datetime.date):
                    df[col] = pd.to_datetime(df[col])
        schema = ",".join(f"`{c}` Nullable({types[df[c].dtype.kind]})" for c in df)
        ch.command(f"DROP TABLE IF EXISTS retail.{name}_next")
        ch.command(f"CREATE TABLE retail.{name}_next ({schema}) ENGINE=MergeTree ORDER BY tuple()")
        ch.insert(
            "retail." + name + "_next",
            df.astype(object).where(pd.notna(df), None).values.tolist(),
            column_names=df.columns.tolist(),
        )
        ch.command(f"CREATE TABLE IF NOT EXISTS retail.{name} AS retail.{name}_next")
        ch.command(f"EXCHANGE TABLES retail.{name} AND retail.{name}_next")
        ch.command(f"DROP TABLE retail.{name}_next")


if __name__ == "__main__":
    run()
