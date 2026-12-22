import json
import os
import sqlite3
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import httpx
import pandas as pd

from .api import Event
from .common import ROOT, group


@lru_cache
def client():
    import boto3

    return boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"], region_name="us-east-1")


def upload(path):
    if os.getenv("S3_ENDPOINT"):
        client().upload_file(str(path), os.getenv("BUCKET", "olist"), str(path.relative_to(ROOT)))


def sync():
    client()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for layer in ["bronze", "silver", "gold"]:
            list(pool.map(upload, (ROOT / layer).rglob("*.parquet")))


def bronze(rows, key):
    clean = []
    for r in rows:
        row = Event.model_validate({k: v for k, v in r.items() if k != "arm"}).model_dump(
            mode="json"
        )
        row["arm"] = None if row["version"] == "olist" else group(row["uid"])
        clean.append(row)
    if not clean:
        return
    df = pd.DataFrame(clean).drop_duplicates("event_id")
    df["arm"] = df.arm.astype("Int32")
    df["event_time"] = pd.to_datetime(df.event_time, utc=True, format="mixed")
    for day, g in df.groupby(df.event_time.dt.date):
        path = ROOT / "bronze" / "events" / f"day={day}" / f"{key}.parquet"
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        g.to_parquet(tmp, index=False, coerce_timestamps="us")
        tmp.replace(path)
        upload(path)


def local():
    with sqlite3.connect(ROOT / "events.sqlite") as con:
        events = [json.loads(r[0]) for r in con.execute("select payload from events")]
    bronze(events, "local")


def sink(batch):
    parts = {}
    for message in batch:
        if message.error():
            raise RuntimeError(message.error())
        if not message.value():
            continue
        data = json.loads(message.value())
        after = data.get("payload", data).get("after")
        if after:
            payload = after["payload"]
            event = json.loads(payload) if isinstance(payload, str) else payload
            parts.setdefault(message.partition(), []).append((message.offset(), event))
    for part, messages in parts.items():
        bronze([row for _, row in messages], f"{part}-{messages[0][0]}-{messages[-1][0]}")


def consume():
    from confluent_kafka import Consumer

    c = Consumer(
        {
            "bootstrap.servers": os.environ["KAFKA"],
            "group.id": "lake-v1",
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
        }
    )
    c.subscribe(["retail.public.events"])
    try:
        while True:
            batch = c.consume(num_messages=1000, timeout=5)
            sink(batch)
            if batch:
                c.commit(asynchronous=False)
    finally:
        c.close()


def order_events():
    """One real event per Olist line. Source order IDs make retries deterministic."""
    from .lake import sales

    s = sales()
    s["event_time"] = s.ts.dt.tz_localize(
        "America/Sao_Paulo", ambiguous=False, nonexistent="shift_forward"
    ).dt.tz_convert("UTC")
    for r in s.itertuples():
        yield dict(
            uid=r.uid,
            kind="purchase",
            version="olist",
            event_time=r.event_time.isoformat(),
            event_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"olist/{r.order_id}/{r.order_item_id}")),
            product_id=r.product_id,
            amount=r.price,
        )


def generate(url=None):
    """Replay the source using bulk HTTP writes or the same validated local sink."""
    from itertools import islice

    rows = order_events()
    with httpx.Client(timeout=60) as session:
        batch_id = 0
        while batch := list(islice(rows, 2000)):
            if url:
                session.post(url + "/events/bulk", json=batch).raise_for_status()
            else:
                bronze(batch, f"olist-{batch_id:05d}")
            batch_id += 1


if __name__ == "__main__":
    {
        "sync": sync,
        "consume": consume,
        "local": local,
        "generate": lambda: generate(os.getenv("API_URL")),
    }[sys.argv[1]]()
