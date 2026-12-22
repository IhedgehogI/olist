import json
import os
from pathlib import Path

import duckdb
import pandas as pd

from .common import GOLD, OUT, ROOT, write


def check(df, key, required):
    if df.empty or df[required].isna().any().any() or df.duplicated(key).any():
        raise ValueError(f"Failed contract {key}")


def partition(df, folder, col):
    for day, g in df.groupby(df[col].dt.strftime("%Y-%m")):
        p = folder / f"month={day}"
        p.mkdir(exist_ok=True, parents=True)
        tmp = p / "data.tmp"
        g.to_parquet(tmp, index=False)
        dest = p / "data.parquet"
        if dest.exists() and dest.read_bytes() == tmp.read_bytes():
            tmp.unlink()
        else:
            tmp.replace(dest)


def build():
    db = duckdb.connect(str(ROOT / "local.duckdb"))
    profile = {}
    for name, spec in json.loads(Path("docs/contracts.json").read_text()).items():
        file = ROOT / "raw" / spec["file"]
        df = pd.read_csv(
            file,
            dtype={
                "customer_zip_code_prefix": str,
                "seller_zip_code_prefix": str,
                "geolocation_zip_code_prefix": str,
            },
        )
        if list(df) != spec["columns"]:
            raise ValueError(f"schema drift {name}")
        profile[name] = dict(
            rows=len(df), duplicates=int(df.duplicated().sum()), missing=df.isna().sum().to_dict()
        )
        bronze = ROOT / "bronze" / name
        bronze.mkdir(parents=True, exist_ok=True)
        df.to_parquet(bronze / "snapshot.parquet", index=False)
        db.execute(f"create or replace table {name} as select * from df")
    for table, key in [
        ("orders", "order_id"),
        ("customers", "customer_id"),
        ("products", "product_id"),
        ("sellers", "seller_id"),
        ("order_items", "order_id,order_item_id"),
        ("order_payments", "order_id,payment_sequential"),
    ]:
        if db.sql(
            f"select 1 from {table} group by {key} having count(*)>1 limit 1"
        ).fetchone() or any(
            db.sql(f"select 1 from {table} where {c} is null limit 1").fetchone()
            for c in key.split(",")
        ):
            raise ValueError(table)
    for child, parent, key in [
        ("orders", "customers", "customer_id"),
        ("order_items", "orders", "order_id"),
        ("order_items", "products", "product_id"),
        ("order_items", "sellers", "seller_id"),
        ("order_payments", "orders", "order_id"),
        ("order_reviews", "orders", "order_id"),
    ]:
        if db.sql(f"select 1 from {child} anti join {parent} using({key}) limit 1").fetchone():
            raise ValueError(child)
    db.execute(Path("sql/silver.sql").read_text())
    lines = db.table("sales").df()
    check(lines, ["order_id", "order_item_id"], ["uid", "ts", "price", "product_id"])
    if (lines.price <= 0).any():
        raise ValueError("price")
    profile["sales"] = {
        "rows": len(lines),
        "users": lines.uid.nunique(),
        "orders": lines.order_id.nunique(),
        "min": lines.ts.min(),
        "max": lines.ts.max(),
        "gmv": round(lines.price.sum(), 2),
        "price_p999": lines.price.quantile(0.999),
        "price_max": lines.price.max(),
    }
    profile["statuses"] = dict(
        db.sql("select order_status,count(*) from orders group by 1").fetchall()
    )
    partition(lines, ROOT / "silver" / "sales", "ts")
    db.execute(Path("sql/gold.sql").read_text())
    for name in ["daily", "cohorts", "rfm", "funnel", "monthly", "demand", "price_history"]:
        df = db.table(name).df()
        df.to_parquet(GOLD / f"{name}.parquet", index=False)
        if name not in ("rfm", "demand", "price_history"):
            df.to_csv(OUT / f"{name}.csv", index=False)
    write(OUT / "quality.json", profile)
    db.close()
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
