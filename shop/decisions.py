"""Snapshot-consistent offer reads for the REST and gRPC adapters."""

import asyncio
import json
import os
from collections.abc import Sequence
from contextlib import suppress
from functools import lru_cache
from pathlib import Path

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from . import registry
from .contracts import Offer
from .policy import lookup

CACHE_SECONDS = 300


class ModelUnavailable(RuntimeError):
    """The active snapshot is missing or unreadable."""


def active_version() -> str:
    try:
        version = registry.read_state().get("champion")
    except (OSError, ValueError) as exc:
        raise ModelUnavailable("Registry unavailable") from exc
    if not version:
        raise ModelUnavailable("Awaiting champion")
    return version


@lru_cache(maxsize=2)
def _bundle(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ModelUnavailable("Offer snapshot unavailable") from exc


def _offer(uid: str, version: str, snapshot: dict) -> Offer:
    return Offer(uid=uid, version=version, **lookup(snapshot, uid))


class Decisions:
    """Redis is optional. Each batch uses one registry read, one MGET and ordered output."""

    def __init__(self, cache: Redis | None = None):
        self.cache = cache

    @classmethod
    def configured(cls) -> "Decisions":
        url = os.getenv("REDIS_URL")
        return cls(
            Redis.from_url(url, socket_timeout=0.3, socket_connect_timeout=0.3) if url else None
        )

    async def close(self) -> None:
        if self.cache is not None:
            await self.cache.aclose()

    async def get(self, uid: str) -> Offer:
        return (await self.batch([uid]))[0]

    async def batch(self, uids: Sequence[str]) -> list[Offer]:
        version = active_version()
        keys = {uid: f"offer:{version}:{uid}" for uid in uids}
        found = await self._cached(keys, version)
        missing = keys.keys() - found.keys()
        if missing:
            snapshot = await asyncio.to_thread(_bundle, registry.STORE / version / "bundle.json")
            fresh = {uid: _offer(uid, version, snapshot) for uid in missing}
            if self.cache is not None:
                with suppress(RedisError):
                    async with self.cache.pipeline(transaction=False) as pipe:
                        for uid, offer in fresh.items():
                            pipe.setex(keys[uid], CACHE_SECONDS, offer.model_dump_json())
                        await pipe.execute()
            found.update(fresh)
        return [found[uid] for uid in uids]

    async def _cached(self, keys: dict[str, str], version: str) -> dict[str, Offer]:
        if self.cache is None or not keys:
            return {}
        try:
            values = await self.cache.mget(list(keys.values()))
        except RedisError:
            return {}
        hits = {}
        for uid, value in zip(keys, values, strict=True):
            if value:
                with suppress(ValidationError):
                    offer = Offer.model_validate_json(value)
                    if offer.uid == uid and offer.version == version:
                        hits[uid] = offer
        return hits
