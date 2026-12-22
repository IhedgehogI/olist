import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import grpc
import pytest
from fastapi.testclient import TestClient

from shop import api, event_store, offer_pb2, offer_pb2_grpc, registry
from shop.decisions import Decisions
from shop.grpc_server import Server


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("PG_DSN", raising=False)
    monkeypatch.setattr(api, "decisions", Decisions())
    monkeypatch.setattr(event_store, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "STORE", tmp_path)
    return TestClient(api.app)


def setup_model(path):
    (path / "state.json").write_text('{"champion":"demo","previous":"old"}')
    (path / "demo").mkdir()
    for name in registry.MODEL_FILES:
        (path / "demo" / name).touch()
    (path / "demo" / "bundle.json").write_text('{"offers":{},"popular":["a","b"]}')


def test_event_idempotent(client):
    e = {
        "uid": "abc",
        "event_id": str(uuid.uuid4()),
        "kind": "view",
        "event_time": datetime.now(UTC).isoformat(),
    }
    assert client.post("/events", json=e).json() == {"inserted": True}
    assert client.post("/events", json=e).json() == {"inserted": False}
    for change in [
        {"amount": -1},
        {"event_time": (datetime.now(UTC) + timedelta(days=1)).isoformat()},
        {"kind": "purchase"},
        {"extra": 2},
        {"uid": "/"},
    ]:
        assert client.post("/events", json=e | change).status_code == 422


def test_readiness_and_batch(client, tmp_path):
    assert client.get("/ready").status_code == 503
    assert client.get("/offers/abc").status_code == 503
    setup_model(tmp_path)
    assert client.get("/ready").status_code == 200
    offer = client.get("/offers/abc").json()
    assert not offer["communicate"] and offer["risk"] is None
    assert client.post("/batch", json=["abc"]).json() == [offer]
    assert client.post("/batch", json=["bad?uid"]).status_code == 422
    assert b"retail_requests_total" in client.get("/metrics").content


def test_grpc(client, tmp_path):
    setup_model(tmp_path)

    async def check():
        server = grpc.aio.server()
        offer_pb2_grpc.add_DecisionServicer_to_server(Server(api.decisions), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                stub = offer_pb2_grpc.DecisionStub(channel)
                out = await stub.GetOffer(offer_pb2.Query(uid="new"), timeout=10)
                assert list(out.products) == ["a", "b"] and not out.HasField("risk")
                with pytest.raises(grpc.aio.AioRpcError):
                    await stub.GetOffer(offer_pb2.Query(uid="bad!"))
        finally:
            await server.stop(0)

    asyncio.run(check())


def test_bulk_is_atomic_and_replay_matches_single(client, tmp_path):
    import json
    import sqlite3

    first = dict(
        uid="u1", kind="view", event_time="2018-07-31T12:00:00Z", event_id=str(uuid.uuid4())
    )
    second = {**first, "event_id": str(uuid.uuid4()), "version": "olist"}
    assert client.post("/events", json=first).json() == {"inserted": True}
    conflict = {**first, "uid": "other"}
    response = client.post("/events/bulk", json=[second, conflict])
    assert response.status_code == 409
    assert response.json()["event_id"] == first["event_id"]
    assert client.post("/events/bulk", json=[first, second, second]).json() == {"inserted": 1}
    assert client.post("/events", json=second).json() == {"inserted": False}
    assert client.post("/events/bulk", json=[first, conflict]).status_code == 409
    with sqlite3.connect(tmp_path / "events.sqlite") as db:
        rows = [
            json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY rowid")
        ]
    assert rows[0]["arm"] in (0, 1)
    assert rows[1]["arm"] is None


def test_batch_is_pinned_to_one_version(client, tmp_path, monkeypatch):
    from unittest.mock import Mock

    setup_model(tmp_path)
    state = Mock(side_effect=[{"champion": "demo"}, {"champion": "missing"}])
    monkeypatch.setattr(registry, "read_state", state)
    response = client.post("/batch", json=["b", "a", "b"])
    assert response.status_code == 200
    assert [o["uid"] for o in response.json()] == ["b", "a", "b"]
    state.assert_called_once()


@pytest.mark.parametrize("corrupt", [True, False])
def test_cache_is_optional(client, tmp_path, corrupt):
    from unittest.mock import AsyncMock, MagicMock

    from redis.exceptions import ConnectionError

    setup_model(tmp_path)
    cache = MagicMock()
    if corrupt:
        cache.mget = AsyncMock(return_value=[b"invalid"])
    else:
        cache.mget = AsyncMock(side_effect=ConnectionError())
    cache.pipeline.side_effect = ConnectionError()
    api.decisions.cache = cache
    result = client.post("/batch", json=["u", "u"])
    assert result.status_code == 200
    assert [r["products"] for r in result.json()] == [["a", "b"], ["a", "b"]]
    cache.mget.assert_awaited_once_with(["offer:demo:u"])


def test_incomplete_snapshot(client, tmp_path):
    setup_model(tmp_path)
    (tmp_path / "demo" / "scorer.pt").unlink()
    assert client.get("/ready").status_code == 503
    (tmp_path / "demo" / "bundle.json").unlink()
    assert client.get("/offers/user").status_code == 503
    (tmp_path / "state.json").write_text("broken")
    assert client.get("/ready").status_code == 503
