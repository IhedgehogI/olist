import asyncio
import uuid
from datetime import datetime, timedelta, timezone

import grpc
import pytest
from fastapi.testclient import TestClient

from shop import api, offer_pb2, offer_pb2_grpc, registry
from shop.grpc_server import Server


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("PG_DSN", raising=False)
    monkeypatch.setattr(api, "cache", None)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "STORE", tmp_path)
    monkeypatch.setattr(api, "STORE", tmp_path)
    api.bundle.cache_clear()
    return TestClient(api.app)


def setup_model(path):
    (path / "state.json").write_text('{"champion":"demo","previous":"old"}')
    (path / "demo").mkdir()
    (path / "demo" / "bundle.json").write_text('{"offers":{},"popular":["a","b"]}')


def test_event_idempotent(client):
    e = {
        "uid": "abc",
        "event_id": str(uuid.uuid4()),
        "kind": "view",
        "event_time": datetime.now(timezone.utc).isoformat(),
    }
    assert client.post("/events", json=e).json() == {"inserted": True}
    assert client.post("/events", json=e).json() == {"inserted": False}
    for change in [
        {"amount": -1},
        {"event_time": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()},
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
    registry.rollback()
    assert registry.read_state()["champion"] == "old"


def test_grpc(client, tmp_path):
    setup_model(tmp_path)

    async def check():
        server = grpc.aio.server()
        offer_pb2_grpc.add_DecisionServicer_to_server(Server(), server)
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
