"""In-memory TTL cache behavior."""

import time

from runsafe.cache.backend import InMemoryTTLCache, user_cache_prefix


def test_set_get_roundtrip() -> None:
    cache = InMemoryTTLCache()
    cache.set("k", {"a": 1}, ttl_seconds=60)
    assert cache.get("k") == {"a": 1}


def test_missing_key_returns_none() -> None:
    assert InMemoryTTLCache().get("nope") is None


def test_expiry() -> None:
    cache = InMemoryTTLCache()
    cache.set("k", "v", ttl_seconds=60)
    # Reach inside to expire deterministically instead of sleeping
    _expires_at, payload = cache._store["k"]
    cache._store["k"] = (time.monotonic() - 1, payload)
    assert cache.get("k") is None


def test_zero_ttl_is_noop() -> None:
    cache = InMemoryTTLCache()
    cache.set("k", "v", ttl_seconds=0)
    assert cache.get("k") is None


def test_delete_prefix_scopes_invalidation() -> None:
    cache = InMemoryTTLCache()
    cache.set(f"{user_cache_prefix(1)}stats", 1, 60)
    cache.set(f"{user_cache_prefix(1)}recommendation:en", 2, 60)
    cache.set(f"{user_cache_prefix(2)}stats", 3, 60)
    cache.delete_prefix(user_cache_prefix(1))
    assert cache.get(f"{user_cache_prefix(1)}stats") is None
    assert cache.get(f"{user_cache_prefix(1)}recommendation:en") is None
    assert cache.get(f"{user_cache_prefix(2)}stats") == 3


def test_lru_eviction_caps_size() -> None:
    cache = InMemoryTTLCache(max_entries=3)
    for i in range(5):
        cache.set(f"k{i}", i, 60)
    assert cache.get("k0") is None
    assert cache.get("k1") is None
    assert cache.get("k4") == 4
