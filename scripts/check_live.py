"""Read-only protocol checks and independent reconciliation against the source."""

import asyncio
import json
import os

import grpc
import httpx
import pandas as pd
import psycopg

from shop import offer_pb2, offer_pb2_grpc
from shop.common import GOLD, OUT, write
from shop.contracts import FEATURES


async def run():
    profiles = pd.read_parquet(GOLD / "risk.parquet")
    row = profiles.iloc[0]
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=40) as api:
        ready = (await api.get("/ready")).raise_for_status().json()
        offer = (await api.get("/offers/" + row.uid)).raise_for_status().json()
        score = (await api.post("/score", json=row[FEATURES].to_dict())).raise_for_status().json()
        assert abs(score["risk"] - offer["risk"]) < 1e-5
        assert ready["version"] == offer["version"] == score["version"]
        uids = [*profiles.uid.head(199), row.uid]
        batch = (await api.post("/batch", json=uids)).raise_for_status().json()
        assert [r["uid"] for r in batch] == uids
        assert all(r["version"] == ready["version"] for r in batch)
        assert batch[0] == batch[-1] == offer
        assert (await api.post("/batch", json=uids)).raise_for_status().json() == batch
    async with grpc.aio.insecure_channel("127.0.0.1:50051") as channel:
        match = await offer_pb2_grpc.DecisionStub(channel).GetOffer(
            offer_pb2.Query(uid=row.uid), timeout=20
        )
        assert list(match.products) == offer["products"] and match.version == offer["version"]
    with psycopg.connect(os.environ["PG_DSN"]) as c:
        n, value = c.execute(
            "select count(*),sum((payload->>'amount')::numeric) from events where payload->>'version'='olist'"
        ).fetchone()
        assert n == 110197 and str(value) == "13221498.11"
    payload = dict(
        version=offer["version"],
        rest_grpc_match=True,
        online_batch_match=True,
        ordered_batch_size=len(uids),
        repeat_batch_match=True,
        source="Olist",
        purchase_lines=n,
        gmv_brl=str(value),
        stock_verified=offer["stock_verified"],
        proposed_send=offer["communicate"],
    )
    write(OUT / "live.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    asyncio.run(run())
