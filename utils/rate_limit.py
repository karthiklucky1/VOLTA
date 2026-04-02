"""
VOLTA Rate Limiting
───────────────────
Simple in-memory sliding-window limiter for per-user request budgeting.

This is process-local by design:
  • cheap and dependency-free for a single app instance
  • good enough for immediate production hardening
  • can later be swapped for Redis without changing the pipeline call site
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    retry_after_seconds: float
    limit: int
    remaining: int


class InMemoryRateLimiter:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window_seconds: int) -> RateLimitResult:
        now = time.monotonic()
        safe_limit = max(1, int(limit))
        with self._lock:
            bucket = self._buckets[key]
            cutoff = now - max(1, window_seconds)
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()  # Drop expired timestamps so the limit recovers automatically.

            if len(bucket) >= safe_limit:
                retry_after = max(0.0, window_seconds - (now - bucket[0]))
                return RateLimitResult(
                    allowed=False,
                    retry_after_seconds=retry_after,
                    limit=safe_limit,
                    remaining=0,
                )

            bucket.append(now)  # Record the accepted hit inside the rolling window.
            return RateLimitResult(
                allowed=True,
                retry_after_seconds=0.0,
                limit=safe_limit,
                remaining=max(safe_limit - len(bucket), 0),
            )
