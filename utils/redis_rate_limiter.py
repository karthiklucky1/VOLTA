"""
VOLTA Redis Rate Limiter
─────────────────────────
Drop-in replacement for InMemoryRateLimiter that stores state in Redis so
the limit is enforced consistently across all worker processes.

Algorithm: Lua-script sliding window using a Redis sorted set per key.
  - Atomic (Lua runs server-side with no round trips between steps)
  - O(log N) per call where N = requests in the current window
  - TTL auto-cleanup prevents unbounded key growth

Usage
─────
    from utils.redis_rate_limiter import RedisRateLimiter, RateLimitResult

    limiter = RedisRateLimiter(redis_url="redis://localhost:6379/0")
    result  = limiter.check("user:alice", limit=12, window_seconds=60)
    if not result.allowed:
        raise RateLimitExceeded(result.retry_after_seconds)

Drop-in swap
─────────────
In pipeline.py (or wherever RATE_LIMITER is instantiated):

    try:
        from utils.redis_rate_limiter import RedisRateLimiter
        RATE_LIMITER = RedisRateLimiter()
    except Exception:
        from utils.rate_limit import InMemoryRateLimiter
        RATE_LIMITER = InMemoryRateLimiter()

This gives Redis when available and falls back to the in-memory version
automatically — no call-site changes needed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from utils.logging import get_logger

log = get_logger("utils.redis_rate_limiter")

# ---------------------------------------------------------------------------
# Lua script — runs atomically on the Redis server
# ---------------------------------------------------------------------------
# KEYS[1]  = the rate-limit bucket key (e.g. "rl:user:alice:60")
# ARGV[1]  = current epoch-ms timestamp (float as string)
# ARGV[2]  = window in milliseconds
# ARGV[3]  = request limit
# ARGV[4]  = key TTL in seconds (= window_seconds + 1 for safety)
#
# Returns [allowed, count_in_window, oldest_ms_in_window]
#   allowed: "1" → allowed, "0" → denied
#
_SLIDING_WINDOW_LUA = """
local key        = KEYS[1]
local now_ms     = tonumber(ARGV[1])
local window_ms  = tonumber(ARGV[2])
local limit      = tonumber(ARGV[3])
local ttl_sec    = tonumber(ARGV[4])
local cutoff_ms  = now_ms - window_ms

-- Remove timestamps older than the window
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff_ms)

-- Count how many timestamps are left in the window
local count = redis.call('ZCARD', key)

if count >= limit then
    -- Denied: return oldest timestamp so caller can compute retry_after
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local oldest_ms = tonumber(oldest[2]) or now_ms
    return {0, count, oldest_ms}
end

-- Allowed: record this request and refresh the TTL
redis.call('ZADD', key, now_ms, now_ms)
redis.call('EXPIRE', key, ttl_sec)
return {1, count + 1, 0}
"""


@dataclass(frozen=True)
class RateLimitResult:
    """Identical interface to utils.rate_limit.RateLimitResult for drop-in use."""
    allowed: bool
    retry_after_seconds: float
    limit: int
    remaining: int


class RedisRateLimiter:
    """
    Multi-process-safe sliding-window rate limiter backed by Redis.
    Requires redis-py:  pip install redis
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        key_prefix: str = "volta:rl:",
    ) -> None:
        try:
            import redis  # type: ignore
            self._redis = redis.from_url(redis_url, decode_responses=True)
            # Register the Lua script once — Redis returns a SHA we reuse
            self._script = self._redis.register_script(_SLIDING_WINDOW_LUA)
            # Validate connectivity
            self._redis.ping()
            log.info(f"RedisRateLimiter: connected  url={redis_url}")
        except Exception as exc:
            log.error(f"RedisRateLimiter: cannot connect to Redis ({exc})")
            raise

        self._prefix = key_prefix

    def check(self, key: str, limit: int, window_seconds: int) -> RateLimitResult:
        """
        Check and consume one request token for `key`.

        Args:
            key:            Identifier (e.g. user ID, IP address)
            limit:          Max requests allowed in the window
            window_seconds: Rolling window length in seconds

        Returns:
            RateLimitResult with .allowed, .retry_after_seconds, .limit, .remaining
        """
        safe_limit  = max(1, int(limit))
        window_ms   = max(1000, int(window_seconds) * 1000)
        now_ms      = int(time.time() * 1000)
        ttl_sec     = window_seconds + 1
        redis_key   = f"{self._prefix}{key}:{window_seconds}"

        try:
            result = self._script(
                keys=[redis_key],
                args=[now_ms, window_ms, safe_limit, ttl_sec],
            )
            allowed_flag, count, oldest_ms = int(result[0]), int(result[1]), float(result[2])

            if allowed_flag == 1:
                return RateLimitResult(
                    allowed=True,
                    retry_after_seconds=0.0,
                    limit=safe_limit,
                    remaining=max(0, safe_limit - count),
                )
            else:
                retry_after = max(0.0, (oldest_ms + window_ms - now_ms) / 1000.0)
                return RateLimitResult(
                    allowed=False,
                    retry_after_seconds=retry_after,
                    limit=safe_limit,
                    remaining=0,
                )

        except Exception as exc:
            # Redis error → fail open (allow the request) and log
            log.error(
                f"RedisRateLimiter.check: Redis error for key={key!r} ({exc}); "
                "failing open — request allowed"
            )
            return RateLimitResult(
                allowed=True,
                retry_after_seconds=0.0,
                limit=safe_limit,
                remaining=safe_limit,
            )


# ---------------------------------------------------------------------------
# Factory helper — use in app startup code
# ---------------------------------------------------------------------------

def make_rate_limiter(redis_url: str | None = None):
    """
    Return a RedisRateLimiter if Redis is reachable, otherwise fall back
    to the process-local InMemoryRateLimiter (no Redis dependency).

    Example:
        RATE_LIMITER = make_rate_limiter(redis_url=CONFIG.system.redis_url)
    """
    from utils.rate_limit import InMemoryRateLimiter

    if redis_url:
        try:
            limiter = RedisRateLimiter(redis_url=redis_url)
            log.info("make_rate_limiter: using Redis backend")
            return limiter
        except Exception as exc:
            log.warning(
                f"make_rate_limiter: Redis unavailable ({exc}), "
                "falling back to InMemoryRateLimiter"
            )

    log.info("make_rate_limiter: using InMemory backend (single-process)")
    return InMemoryRateLimiter()
