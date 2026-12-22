"""Build the Olist snapshot in isolation before replacing any live files."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from .common import OUT, ROOT, write
from .storage import parquet, publish, staged_file

CONTRACTS = Path("docs/contracts.json")
MARTS = ("daily", "cohorts", "rfm", "funnel", "monthly", "demand", "price_history")
CSV_REPORTS = ("daily", "cohorts", "funnel", "monthly")
POSTCODES = ("customer_zip_code_prefix", "seller_zip_code_prefix", "geolocation_zip_code_prefix")


def check(df: pd.DataFrame, key: list[str], required: list[str]) -> None:
    if df.empty or df[required].isna().any().any() or df.duplicated(key).any():
        raise ValueError(f"Failed contract {key}")


def partition(df: pd.DataFrame, folder: Path, col: str) -> None:
    for month, rows in df.groupby(df[col].dt.strftime("%Y-%m")):
        parquet(rows, folder / f"month={month}" / "data.parquet")


def load_sources(db: duckdb.DuckDBPyConnection, stage: Path, contracts: dict) -> dict:
    profile = {}
    for name, spec in contracts.items():
        frame = pd.read_csv(ROOT / "raw" / spec["file"], dtype=dict.fromkeys(POSTCODES, str))
        if list(frame) != spec["columns"]:
            raise ValueError(f"schema drift {name}")
        if keys := spec.get("primary_key"):
            check(frame, keys, keys)
        profile[name] = dict(
            rows=len(frame),
            duplicates=int(frame.duplicated().sum()),
            missing=frame.isna().sum().to_dict(),
        )
        parquet(frame, stage / "bronze" / name / "snapshot.parquet")
        db.from_df(frame).create(name)
    return profile


def validate_references(db: duckdb.DuckDBPyConnection, contracts: dict) -> None:
    for child, spec in contracts.items():
        for key, parent in spec.get("references", {}).items():
            missing = db.sql(f"select 1 from {child} anti join {parent} using({key}) limit 1")
            if missing.fetchone():
                raise ValueError(f"Broken reference {child}.{key} -> {parent}.{key}")


def sales_profile(lines: pd.DataFrame) -> dict:
    check(lines, ["order_id", "order_item_id"], ["uid", "ts", "price", "product_id"])
    if (lines.price <= 0).any():
        raise ValueError("Nonpositive price in sales")
    return {
        "rows": len(lines),
        "users": lines.uid.nunique(),
        "orders": lines.order_id.nunique(),
        "min": lines.ts.min(),
        "max": lines.ts.max(),
        "gmv": round(lines.price.sum(), 2),
        "price_p999": lines.price.quantile(0.999),
        "price_max": lines.price.max(),
    }


def build() -> pd.DataFrame:
    """A failed contract or SQL query leaves the last successful snapshot untouched."""
    contracts = json.loads(CONTRACTS.read_text())
    with TemporaryDirectory(dir=ROOT, prefix=".snapshot-") as work:
        stage = Path(work)
        with duckdb.connect(str(stage / "local.duckdb")) as db:
            profile = load_sources(db, stage, contracts)
            validate_references(db, contracts)
            db.execute(Path("sql/silver.sql").read_text())
            lines = db.table("sales").df()
            profile["sales"] = sales_profile(lines)
            profile["statuses"] = dict(
                db.sql("select order_status,count(*) from orders group by 1").fetchall()
            )
            partition(lines, stage / "silver" / "sales", "ts")
            db.execute(Path("sql/gold.sql").read_text())
            for name in MARTS:
                parquet(db.table(name).df(), stage / "gold" / f"{name}.parquet")

        for path in stage.rglob("*.parquet"):
            publish(path, ROOT / path.relative_to(stage), skip_unchanged=True)
        publish(stage / "local.duckdb", ROOT / "local.duckdb")
    for name in CSV_REPORTS:
        with staged_file(OUT / f"{name}.csv") as csv:
            pd.read_parquet(ROOT / "gold" / f"{name}.parquet").to_csv(csv, index=False)
    write(OUT / "quality.json", profile)
    return lines


def sales():
    return pd.read_parquet(ROOT / "silver" / "sales").sort_values(
        ["ts", "order_id", "order_item_id"]
    )


def ordered_lines():
    """Order items available on the purchase date, regardless of future delivery."""
    with duckdb.connect(str(ROOT / "local.duckdb"), read_only=True) as db:
        return db.sql("select * from ordered_lines order by ts, order_id, order_item_id").df()


if __name__ == "__main__":
    try:
        build()
    except Exception as error:
        write(OUT / "alert.json", {"stage": "lake", "error": str(error)})
        if os.getenv("ALERT_URL"):
            import httpx

            httpx.post(
                os.environ["ALERT_URL"], json={"stage": "lake", "error": str(error)}, timeout=5
            )
        raise
