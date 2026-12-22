"""HTTP transport. Business logic is shared with the streaming and gRPC processes."""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import Field

from . import registry
from .common import OUT, ROOT
from .contracts import UID, BulkReceipt, Event, Features, Offer, Receipt, Score
from .decisions import Decisions, ModelUnavailable, active_version
from .docs import configure
from .event_store import EventConflict, append

decisions = Decisions.configured()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        await decisions.close()


(ROOT / "logs").mkdir(exist_ok=True)
log = logging.getLogger("retail.events")
log.setLevel(logging.INFO)
log.addHandler(RotatingFileHandler(ROOT / "logs" / "access.jsonl", maxBytes=5000000, backupCount=3))
drift = Gauge("retail_model_drift", "1 when drift gate exceeded")
app = FastAPI(
    title="Olist Decisions", version="1.0", docs_url=None, redoc_url=None, lifespan=lifespan
)
latency = Histogram("retail_latency_seconds", "Latency", ["route"])
calls = Counter("retail_requests", "HTTP calls", ["route", "status"])


@app.exception_handler(EventConflict)
async def conflict(request, exc: EventConflict):
    return JSONResponse(
        status_code=409, content={"detail": "Conflicting event_id", "event_id": str(exc)}
    )


@app.exception_handler(ModelUnavailable)
async def unavailable(request, exc: ModelUnavailable):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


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


@app.post(
    "/events",
    status_code=202,
    tags=["События"],
    summary="Записать одно событие",
    responses={409: {"description": "Другие данные с тем же event_id"}},
)
async def ingest(event: Event) -> Receipt:
    return Receipt(inserted=bool(await asyncio.to_thread(append, [event])))


@app.post(
    "/events/bulk",
    status_code=202,
    tags=["События"],
    summary="Записать пакет одной транзакцией",
    responses={409: {"description": "Конфликт event_id, весь пакет отменён"}},
)
async def ingest_bulk(
    events: Annotated[list[Event], Field(min_length=1, max_length=2000)],
) -> BulkReceipt:
    return BulkReceipt(inserted=await asyncio.to_thread(append, events))


@app.get(
    "/offers/{uid}", tags=["Прогнозы и предложения"], summary="Получить предложение покупателю"
)
async def decide(uid: UID) -> Offer:
    return await decisions.get(uid)


@app.post(
    "/batch",
    tags=["Прогнозы и предложения"],
    summary="Получить предложения одной версии в порядке запроса",
)
async def batch(uids: Annotated[list[UID], Field(min_length=1, max_length=200)]) -> list[Offer]:
    return await decisions.batch(uids)


@app.post(
    "/score",
    tags=["Прогнозы и предложения"],
    summary="Оценить риск отсутствия нового заказа за 30 дней на GPU",
)
async def score_customer(features: Features) -> Score:
    import pandas as pd

    version = active_version()
    try:
        from .online import score

        risk = await asyncio.to_thread(score, version, pd.DataFrame([features.model_dump()]))
    except (ImportError, RuntimeError, OSError) as exc:
        raise HTTPException(503, "GPU scorer unavailable") from exc
    return Score(risk=float(risk[0]), version=version)


@app.get("/health", tags=["Состояние"], summary="Проверить доступность процесса")
async def health():
    return {"alive": True}


@app.get("/ready", tags=["Состояние"], summary="Проверить наличие рабочей версии")
async def ready():
    version = active_version()
    directory = registry.STORE / version
    if not all((directory / name).is_file() for name in registry.MODEL_FILES):
        raise ModelUnavailable("Incomplete model snapshot")
    return {"version": version}


@app.get("/metrics", tags=["Состояние"], summary="Прочитать счётчики Prometheus")
async def metrics():
    path = OUT / "drift.json"
    if path.exists():
        drift.set(int(json.loads(path.read_text())["flag"]))
    return Response(content=generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


configure(app)
