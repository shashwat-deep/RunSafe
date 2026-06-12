"""Caching layer with pluggable backends.

Defaults to a dependency-free in-process TTL cache; set ``RUNSAFE_REDIS_URL``
to switch to a (self-hosted) Redis instance for multi-worker deployments.
Values must be JSON-serializable so both backends behave identically.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from threading import Lock
from typing import Any, Protocol

from loguru import logger

from runsafe.config import Settings


class CacheBackend(Protocol):
    def get(self, key: str) -> Any | None: ...

    def set(self, key: str, value: Any, ttl_seconds: int) -> None: ...

    def delete_prefix(self, prefix: str) -> None: ...

    def clear(self) -> None: ...


class InMemoryTTLCache:
    """Thread-safe TTL cache with LRU eviction. Suitable for a single process."""

    def __init__(self, max_entries: int = 4096) -> None:
        self._max_entries = max_entries
        self._store: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, payload = entry
            if time.monotonic() >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return json.loads(payload)

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        with self._lock:
            self._store[key] = (time.monotonic() + ttl_seconds, json.dumps(value))
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def delete_prefix(self, prefix: str) -> None:
        with self._lock:
            for key in [k for k in self._store if k.startswith(prefix)]:
                del self._store[key]

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class RedisCache:
    """Redis-backed cache (requires the ``redis`` extra)."""

    def __init__(self, url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(url, decode_responses=True)

    def get(self, key: str) -> Any | None:
        payload = self._client.get(key)
        return json.loads(payload) if payload is not None else None

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        self._client.set(key, json.dumps(value), ex=ttl_seconds)

    def delete_prefix(self, prefix: str) -> None:
        keys = list(self._client.scan_iter(match=f"{prefix}*"))
        if keys:
            self._client.delete(*keys)

    def clear(self) -> None:
        self._client.flushdb()


def build_cache(settings: Settings) -> CacheBackend:
    if settings.redis_url:
        logger.info("Cache backend: redis")
        return RedisCache(settings.redis_url)
    logger.info("Cache backend: in-memory TTL")
    return InMemoryTTLCache()


def user_cache_prefix(user_id: int) -> str:
    return f"user:{user_id}:"
