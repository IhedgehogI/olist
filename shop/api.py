import asyncio
import json
import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from redis.asyncio import Redis
from redis.exceptions import RedisError

from .common import OUT, ROOT, group
from .docs import configure
from .registry import STORE, lookup, read_state

(ROOT / "logs").mkdir(exist_ok=True)
log = logging.getLogger("retail.events")
log.setLevel(logging.INFO)
log.addHandler(RotatingFileHandler(ROOT / "logs" / "access.jsonl", maxBytes=5000000, backupCount=3))
drift = Gauge("retail_model_drift", "1 when drift gate exceeded")
app = FastAPI(title="Olist Decisions", version="1.0", docs_url=None, redoc_url=None)
latency = Histogram("retail_latency_seconds", "Latency", ["route"])
calls = Counter("retail_requests", "HTTP calls", ["route", "status"])
cache = (
    Redis.from_url(os.environ["REDIS_URL"], socket_timeout=0.3, socket_connect_timeout=0.3)
    if os.getenv("REDIS_URL")
    else None
)
UID = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: uuid.UUID
    uid: UID
    event_time: AwareDatetime
    kind: Literal["view", "cart", "purchase", "exposure", "unsubscribe"]
    product_id: UID | None = None
    amount: float = Field(default=0, ge=0, allow_inf_nan=False)
    version: str = Field(default="1", max_length=64)

    @model_validator(mode="after")
    def validate_event(self):
        if self.event_time > datetime.now(timezone.utc) + timedelta(minutes=5):
            raise ValueError("future event")
        if self.kind == "purchase" and (not self.product_id or self.amount <= 0):
            raise ValueError("missing purchase fields")
        return self


class Offer(BaseModel):
    uid: str
    risk: float | None
    cate: float | None
    arm: int | None
    stock_verified: bool
    eligible: bool
    communicate: bool
    products: list[str]
    net_brl: float | None
    version: str


def insert(row):
    if os.getenv("PG_DSN"):
        import psycopg

        with psycopg.connect(os.environ["PG_DSN"]) as con:
            return (
                con.execute(
                    "INSERT INTO events(event_id,payload) VALUES(%s,%s::jsonb) ON CONFLICT DO NOTHING",
                    (row["event_id"], json.dumps(row)),
                ).rowcount
                == 1
            )
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(ROOT / "events.sqlite")) as con, con:
        con.execute("create table if not exists events(id text primary key,payload text)")
        return (
            con.execute(
                "insert or ignore into events values (?,?)", (row["event_id"], json.dumps(row))
            ).rowcount
            == 1
        )


@app.middleware("http")
async def observe(request, call_next):
    start = time.monotonic()
    status = 500
    try:
        res = await call_next(request)
        status = res.status_code
        return res
    finally:
        route = getattr(request.scope.get("route"), "path", "other")
        elapsed = time.monotonic() - start
        calls.labels(route, status).inc()
        latency.labels(route).observe(elapsed)
        log.info(json.dumps(dict(route=route, status=status, ms=round(1000 * elapsed, 2))))


@app.post("/events", status_code=202)
async def ingest(event: Event):
    row = event.model_dump(mode="json")
    row["arm"] = None if row["version"] == "olist" else group(row["uid"])
    return {"inserted": await asyncio.to_thread(insert, row)}


@lru_cache(maxsize=2)
def bundle(v):
    return json.loads((STORE / v / "bundle.json").read_text())


@app.get("/offers/{uid}")
async def decide(uid: UID) -> Offer:
    v = read_state().get("champion")
    if not v:
        raise HTTPException(503, "Awaiting champion")
    key = f"offer:{v}:{uid}"
    if cache:
        try:
            hit = await cache.get(key)
            if hit:
                return Offer.model_validate_json(hit)
        except RedisError:
            pass
    result = Offer(uid=uid, version=v, **lookup(await asyncio.to_thread(bundle, v), uid))
    if cache:
        try:
            await cache.setex(key, 300, result.model_dump_json())
        except RedisError:
            pass
    return result


@app.post("/batch")
async def batch(uids: Annotated[list[UID], Field(min_length=1, max_length=200)]) -> list[Offer]:
    return await asyncio.gather(*(decide(uid) for uid in uids))


@app.get("/health")
async def health():
    return {"alive": True}


@app.get("/ready")
async def ready():
    v = read_state().get("champion")
    if not v or not (STORE / v / "bundle.json").is_file():
        raise HTTPException(503)
    return {"version": v}


@app.get("/metrics")
async def metrics():
    path = OUT / "drift.json"
    if path.exists():
        drift.set(int(json.loads(path.read_text())["flag"]))
    return Response(content=generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    recency: int = Field(ge=0, le=89)
    frequency: int = Field(ge=1)
    monetary: float = Field(gt=0)
    units: int = Field(ge=1)
    span: int = Field(ge=0, le=89)
    sp: Literal[0, 1]
    weekend: Literal[0, 1]


@app.post("/score")
async def score_customer(features: Features):
    """Online CUDA inference from point-in-time features, no order lookup."""
    import pandas as pd

    version = read_state().get("champion")
    if not version:
        raise HTTPException(503, "Awaiting champion")
    try:
        from .online import score

        risk = await asyncio.to_thread(score, version, pd.DataFrame([features.model_dump()]))
    except (ImportError, RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(503, "GPU scorer unavailable") from exc
    return {"risk": float(risk[0]), "version": version}


def insert_many(events):
    if not os.getenv("PG_DSN"):
        return sum(insert(row) for row in events)
    import psycopg

    with psycopg.connect(os.environ["PG_DSN"]) as con:
        statement = """INSERT INTO events(event_id,payload)
            SELECT (value->>'event_id')::uuid,value FROM jsonb_array_elements(%s::jsonb)
            ON CONFLICT DO NOTHING"""
        return con.execute(statement, (json.dumps(events),)).rowcount


@app.post("/events/bulk", status_code=202)
async def ingest_bulk(events: Annotated[list[Event], Field(min_length=1, max_length=2000)]):
    return {
        "inserted": await asyncio.to_thread(
            insert_many, [e.model_dump(mode="json") for e in events]
        )
    }


configure(app)
