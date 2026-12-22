import pandas as pd

from .common import GOLD
from .storage import parquet


def run():
    a = pd.concat([pd.read_parquet(GOLD / f"{f}.parquet") for f in ["reference", "risk"]])
    f = a[["uid", "cutoff", "monetary", "frequency", "recency"]].rename(
        columns={"cutoff": "event_timestamp"}
    )
    f["event_timestamp"] = pd.to_datetime(f.event_timestamp, utc=True)
    parquet(
        f.astype({"recency": "int64", "frequency": "int64", "monetary": "float64"}),
        GOLD / "feast.parquet",
    )


if __name__ == "__main__":
    run()
