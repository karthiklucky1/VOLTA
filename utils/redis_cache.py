"""
VOLTA Redis Cache Layer  (L1 memory + L2 Redis)
────────────────────────────────────────────────
Provides a two-level cache so VOLTA works with low latency in production
and stays consistent across multiple worker processes.

Architecture
────────────
  L1 — process-local dict (bounded by `l1_max_size`, LRU eviction)
        Hot reads: ~0 ms, zero network round-trip
  L2 — Redis sorted-set / string store (shared across all workers)
        Shared truth: ~1-2 ms, survives worker restarts

Read path:   L1 hit → return immediately
             L1 miss → try L2 → if hit, populate L1, return
             L2 miss → return None (cache miss)

Write path:  write to L2 first (shared truth),
             then update L1 (hot copy)

Usage
──────
    from utils.redis_cache import RedisCache, make_cache

    cache = make_cache(redis_url=CONFIG.system.redis_url)
    cache.set("exact:query_hash", serialised_entry, ttl_seconds=1800)
    value = cache.get("exact:query_hash")

The cache is generic (bytes/str values). Serialisation (JSON/pickle) is
the caller's responsibility — keeps this layer simple and testable.

If Redis is unavailable, `make_cache()` returns an `InMemoryCache` fallback
that behaves identically but is process-local only.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Optional

from utils.logging import get_logger

log = get_logger("utils.redis_cache")

# ---------------------------------------------------------------------------
# In-memory L1 (LRU)
# ---------------------------------------------------------------------------

class _LRUCache:
    """Thread-safe bounded LRU cache backed by an OrderedDict."""

    def __init__(self, max_size: int = 512) -> None:
        self._max   = max(1, max_size)
        self._data: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._lock  = threading.RLock()

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            if key not in self._data:
                return None
            value, expires_at = self._data[key]
            if expires_at > 0 and time.time() > expires_at:
                del self._data[key]
                return None
            self._data.move_to_end(key)   # mark as recently used
            return value

    def set(self, key: str, value: str, ttl_seconds: int = 0) -> None:
        expires_at = (time.time() + ttl_seconds) if ttl_seconds > 0 else 0.0
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (value, expires_at)
            if len(self._data) > self._max:
                self._data.popitem(last=False)   # evict LRU

    def delete(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._data)

    def keys_snapshot(self) -> list[str]:
        with self._lock:
            return list(self._data.keys())


# ---------------------------------------------------------------------------
# Pure in-memory cache (L1 only, for single-process / no-Redis fallback)
# ---------------------------------------------------------------------------

class InMemoryCache:
    """
    Process-local cache that mirrors the RedisCache interface.
    Use this when Redis is not available.
    """

    def __init__(self, max_size: int = 512) -> None:
        self._l1 = _LRUCache(max_size)

    def get(self, key: str) -> Optional[str]:
        return self._l1.get(key)

    def set(self, key: str, value: str, ttl_seconds: int = 1800) -> None:
        self._l1.set(key, value, ttl_seconds)

    def delete(self, key: str) -> None:
        self._l1.delete(key)

    def exists(self, key: str) -> bool:
        return self._l1.get(key) is not None

    def clear(self) -> None:
        self._l1.clear()

    def backend(self) -> str:
        return "memory"

    def list_keys(self, limit: int = 512) -> list[str]:
        keys = self._l1.keys_snapshot()
        if limit <= 0:
            return []
        return keys[-limit:]


# ---------------------------------------------------------------------------
# L1 + L2 Redis cache
# ---------------------------------------------------------------------------

class RedisCache:
    """
    Two-level cache: process-local LRU (L1) backed by Redis (L2).

    All values are stored as strings. Callers handle JSON/pickle
    serialisation so this class stays dependency-free beyond redis-py.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        key_prefix: str = "volta:cache:",
        l1_max_size: int = 512,
    ) -> None:
        try:
            import redis  # type: ignore
            self._redis  = redis.from_url(redis_url, decode_responses=True)
            self._redis.ping()
            log.info(f"RedisCache: connected  url={redis_url}  l1_size={l1_max_size}")
        except Exception as exc:
            log.error(f"RedisCache: cannot connect to Redis ({exc})")
            raise

        self._prefix = key_prefix
        self._l1     = _LRUCache(l1_max_size)
        self._index_key = f"{self._prefix}__index__"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, key: str) -> Optional[str]:
        """Return the cached value for `key`, or None on miss."""
        # L1 — process-local hit
        val = self._l1.get(key)
        if val is not None:
            return val

        # L2 — Redis
        try:
            val = self._redis.get(self._prefix + key)
            if val is not None:
                # Warm L1 — TTL unknown at this point, use a short warm period
                self._l1.set(key, val, ttl_seconds=300)
            return val
        except Exception as exc:
            log.warning(f"RedisCache.get: Redis error for key={key!r} ({exc})")
            return None

    def set(self, key: str, value: str, ttl_seconds: int = 1800) -> None:
        """Write `value` to both L1 and L2 Redis with the given TTL."""
        self._l1.set(key, value, ttl_seconds)
        try:
            self._redis.setex(self._prefix + key, ttl_seconds, value)
            self._redis.zadd(self._index_key, {key: time.time()})
        except Exception as exc:
            log.warning(f"RedisCache.set: Redis error for key={key!r} ({exc})")

    def delete(self, key: str) -> None:
        """Invalidate from both L1 and L2."""
        self._l1.delete(key)
        try:
            self._redis.delete(self._prefix + key)
            self._redis.zrem(self._index_key, key)
        except Exception as exc:
            log.warning(f"RedisCache.delete: Redis error for key={key!r} ({exc})")

    def exists(self, key: str) -> bool:
        """Return True if the key exists in either L1 or L2."""
        if self._l1.get(key) is not None:
            return True
        try:
            return bool(self._redis.exists(self._prefix + key))
        except Exception:
            return False

    def clear(self) -> None:
        """Clear L1. Redis keys expire naturally via TTL (bulk-delete avoided)."""
        self._l1.clear()
        log.warning("RedisCache.clear: L1 cleared; Redis keys expire by TTL")

    def backend(self) -> str:
        return "redis"

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def l1_size(self) -> int:
        return self._l1.size()

    def ping(self) -> bool:
        try:
            return self._redis.ping()
        except Exception:
            return False

    def list_keys(self, limit: int = 512) -> list[str]:
        """Return the most recently written logical keys that still exist in Redis."""
        if limit <= 0:
            return []
        try:
            keys = self._redis.zrevrange(self._index_key, 0, max(0, limit - 1))
            alive: list[str] = []
            stale: list[str] = []
            for key in keys:
                if self._redis.exists(self._prefix + key):
                    alive.append(key)
                else:
                    stale.append(key)
            if stale:
                self._redis.zrem(self._index_key, *stale)
            return alive
        except Exception as exc:
            log.warning(f"RedisCache.list_keys: Redis error ({exc})")
            return []


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def make_cache(
    redis_url: str | None = None,
    key_prefix: str = "volta:cache:",
    l1_max_size: int = 512,
):
    """
    Return a RedisCache (L1+L2) when Redis is reachable, else InMemoryCache.

    Example:
        CACHE = make_cache(redis_url=CONFIG.system.redis_url)
        # Call site is identical regardless of backend:
        CACHE.set(key, value, ttl_seconds=1800)
        value = CACHE.get(key)
    """
    if redis_url:
        try:
            cache = RedisCache(
                redis_url=redis_url,
                key_prefix=key_prefix,
                l1_max_size=l1_max_size,
            )
            log.info("make_cache: using Redis (L1+L2) backend")
            return cache
        except Exception as exc:
            log.warning(
                f"make_cache: Redis unavailable ({exc}), "
                "falling back to InMemoryCache"
            )

    log.info("make_cache: using InMemory (L1-only) backend")
    return InMemoryCache(max_size=l1_max_size)
