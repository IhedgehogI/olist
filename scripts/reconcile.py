"""Reconcile the local Debezium path independently from the file-only replay."""

import json
import os
import time

import clickhouse_connect
import duckdb
import httpx
import pyarrow as pa
import pyarrow.parquet as parquet

from shop.common import OUT, ROOT, write
from shop.stream import client

EXPECTED = (110197, 1322149811)


def check_events(pattern):
    return duckdb.execute(
        """
        with items as (
          select event_id, min(round(amount*100)::bigint) as cents
          from read_parquet(?) where version='olist' and kind='purchase'
          group by event_id
        ) select count(*), sum(cents) from items
        """,
        [str(pattern)],
    ).fetchone()


def validate():
    status = (
        httpx.get(os.environ["CONNECT_URL"] + "/connectors/events/status").raise_for_status().json()
    )
    assert status["connector"]["state"] == "RUNNING"
    assert status["tasks"] and all(t["state"] == "RUNNING" for t in status["tasks"])
    pattern = ROOT / "bronze/events/day=*/[0-9]*-*-*.parquet"
    if not list(ROOT.glob("bronze/events/day=*/[0-9]*-*-*.parquet")):
        raise FileNotFoundError("waiting for Debezium CDC partitions")
    bronze = check_events(pattern)
    assert bronze == EXPECTED, bronze
    silver = check_events(ROOT / "silver/events/day=*/*.parquet")
    assert silver == EXPECTED, silver
    s3 = client()
    raw = s3.get_object(Bucket="olist", Key="gold/events_daily.parquet")["Body"].read()
    events = parquet.read_table(pa.BufferReader(raw)).to_pandas()
    assert round(events.loc[events.version == "olist", "amount"].sum() * 100) == EXPECTED[1]
    keys = {
        item["Key"]
        for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket="olist", Prefix="bronze/events/"
        )
        for item in page.get("Contents", [])
    }
    files = {str(p.relative_to(ROOT)) for p in ROOT.glob("bronze/events/day=*/[0-9]*-*-*.parquet")}
    assert files.issubset(keys)
    warehouse = clickhouse_connect.get_client(
        host=os.environ["CH_HOST"],
        port=int(os.environ["CH_PORT"]),
        username="retail",
        password=os.environ["CH_PASSWORD"],
    )
    orders, cents = warehouse.query(
        "select sum(orders), round(sum(gmv)*100) from retail.commerce"
    ).first_row
    participants = warehouse.query("select sum(participants) from retail.pilot").first_row[0]
    assert (orders, cents, participants) == (96478, EXPECTED[1], 64000)
    report = dict(
        orders=orders,
        gmv_brl=cents / 100,
        unique_cdc_items=bronze[0],
        silver_items=silver[0],
        hillstrom_participants=participants,
        minio_cdc_objects=len(files),
        minio_gold_match=True,
        connector=status["connector"]["state"],
    )
    write(OUT / "reconciliation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    for attempt in range(31):
        try:
            validate()
            break
        except (AssertionError, FileNotFoundError):
            if attempt == 30:
                raise
            time.sleep(5)
