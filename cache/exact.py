"""
Exact Cache
───────────
O(1) lookup by canonical query string.
Evicts LRU entries when max_size is reached.
Automatically respects TTL on read.
"""

from __future__ import annotations

import time
import threading
from collections import OrderedDict
from typing import Optional

from utils.models import CacheEntry
from utils.logging import get_logger

logger = get_logger("cache.exact")


class ExactCache:
    """Thread-safe (GIL-protected) ordered dict backed exact cache."""

    def __init__(self, max_size: int = 1000) -> None:
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._max_size = max_size
        self._lock = threading.RLock()  # Protect shared in-memory state under concurrent requests.

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, canonical_query: str) -> Optional[CacheEntry]:
        key = canonical_query.strip().lower()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                logger.debug(f"MISS (exact): {key!r}")
                return None
            if entry.is_expired:
                logger.debug(f"EXPIRED (exact): {key!r}  age={entry.age_seconds:.0f}s")
                del self._store[key]
                return None
            # Move to end (LRU refresh)
            self._store.move_to_end(key)
            logger.debug(
                f"HIT (exact): {key!r}  "
                f"trust={entry.trust_score:.2f}  "
                f"ttl_remaining={entry.expires_at - time.time():.0f}s"
            )
            return entry

    def peek(self, canonical_query: str) -> Optional[CacheEntry]:
        key = canonical_query.strip().lower()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                entry = self._find_by_canonical_query(key)
            if entry is None:
                return None
            if entry.is_expired:
                self._delete_entry(key, entry)
                return None
            return entry

    def put(self, entry: CacheEntry) -> None:
        key = entry.effective_cache_key
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = entry
            self._evict_if_needed()
            logger.debug(
                f"WRITE (exact): {key!r}  "
                f"ttl={entry.ttl}s  provisional={entry.provisional}"
            )

    def invalidate(self, canonical_query: str) -> bool:
        key = canonical_query.strip().lower()
        with self._lock:
            if key in self._store:
                del self._store[key]
                logger.debug(f"INVALIDATED (exact): {key!r}")
                return True
            entry = self._find_by_canonical_query(key)
            if entry is not None:
                self._delete_entry(key, entry)
                logger.debug(f"INVALIDATED (exact canonical): {key!r}")
                return True
            return False

    def purge_expired(self) -> int:
        with self._lock:
            expired_keys = [k for k, v in self._store.items() if v.is_expired]
            for k in expired_keys:
                del self._store[k]
            if expired_keys:
                logger.debug(f"PURGED {len(expired_keys)} expired exact entries")
            return len(expired_keys)

    def values_snapshot(self) -> list[CacheEntry]:
        # Maintenance tasks use a snapshot so they never iterate a mutating OrderedDict.
        with self._lock:
            return list(self._store.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _evict_if_needed(self) -> None:
        while len(self._store) > self._max_size:
            evicted_key, _ = self._store.popitem(last=False)  # oldest
            logger.debug(f"EVICTED (exact LRU): {evicted_key!r}")

    def _find_by_canonical_query(self, canonical_query: str) -> Optional[CacheEntry]:
        for entry in self._store.values():
            if entry.canonical_query.strip().lower() == canonical_query:
                return entry
        return None

    def _delete_entry(self, lookup_key: str, entry: CacheEntry) -> None:
        exact_key = entry.effective_cache_key
        if exact_key in self._store:
            del self._store[exact_key]
            return
        if lookup_key in self._store:
            del self._store[lookup_key]
