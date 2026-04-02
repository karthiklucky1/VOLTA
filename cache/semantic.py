"""
Semantic Cache
──────────────
Finds cache entries whose *meaning* is similar to a new query, even when the
exact string differs.  Uses mock vector embeddings (cosine similarity).

Hit conditions (ALL must be satisfied):
  1. Cosine similarity ≥ similarity_threshold
  2. Entry not expired (TTL check)
  3. Fact-type compatibility
  4. Time-sensitivity compatibility
"""

from __future__ import annotations

import time
import threading
from typing import List, Optional, Tuple

from config import CONFIG
from utils.models import CacheEntry, QueryResult
from utils.helpers import cosine_similarity, mock_embedding
from utils.embeddings import embed
from utils.logging import get_logger

logger = get_logger("cache.semantic")


# Fact-type pairs that are NOT compatible for semantic reuse
_INCOMPATIBLE_FACT_TYPES: set[Tuple[str, str]] = {
    ("market",    "historical"),
    ("historical","market"),
    ("political", "historical"),
    ("historical","political"),
    ("opinion",   "factual"),
}


class SemanticCache:
    """
    In-memory vector store.  Production replacement: FAISS / Qdrant.
    All stored embeddings are kept normalised for fast cosine computation.
    """

    def __init__(
        self,
        similarity_threshold: float | None = None,
        max_size: int | None = None,
    ) -> None:
        self._threshold  = similarity_threshold or CONFIG.cache.semantic_similarity_threshold
        self._max_size   = max_size or CONFIG.cache.semantic_max_size
        self._entries: List[CacheEntry] = []
        self._lock = threading.RLock()  # Protect vector-store mutations across concurrent lookups/writes.

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, query_result: QueryResult) -> Optional[CacheEntry]:
        """
        Returns the best matching non-expired compatible cache entry,
        or None if no acceptable hit exists.
        """
        best_score: float = -1.0
        best_entry: Optional[CacheEntry] = None

        with self._lock:
            for entry in self._entries:
                if entry.is_expired:
                    continue
                if not self._fact_type_compatible(query_result.fact_type, entry.fact_type):
                    continue
                if not self._time_sensitivity_compatible(
                    query_result.time_sensitive, entry.fact_type
                ):
                    continue

                q_emb = self._embedding_for_query(query_result.canonical_query, len(entry.embedding))
                sim = cosine_similarity(q_emb, entry.embedding)
                if sim > best_score:
                    best_score = sim
                    best_entry = entry

        if best_entry is None or best_score < self._threshold:
            logger.debug(
                f"MISS (semantic): best_score={best_score:.3f}  "
                f"threshold={self._threshold}"
            )
            return None

        logger.debug(
            f"HIT (semantic): similarity={best_score:.3f}  "
            f"query={query_result.canonical_query!r}  "
            f"cached={best_entry.canonical_query!r}  "
            f"ttl_remaining={best_entry.expires_at - time.time():.0f}s"
        )
        return best_entry

    def put(self, entry: CacheEntry) -> None:
        # Recompute embedding if not set
        if not entry.embedding:
            entry.embedding = self._embedding_for_query(entry.canonical_query)
        with self._lock:
            self._entries.append(entry)
            self._evict_if_needed()
            logger.debug(
                f"WRITE (semantic): {entry.canonical_query!r}  "
                f"fact_type={entry.fact_type}  ttl={entry.ttl}s"
            )

    def invalidate(self, canonical_query: str) -> int:
        key = canonical_query.strip().lower()
        with self._lock:
            before = len(self._entries)
            self._entries = [
                entry for entry in self._entries
                if entry.canonical_query.strip().lower() != key
            ]
            removed = before - len(self._entries)
        if removed:
            logger.debug(f"INVALIDATED (semantic): {key!r} removed={removed}")
        return removed

    def purge_expired(self) -> int:
        with self._lock:
            before = len(self._entries)
            self._entries = [e for e in self._entries if not e.is_expired]
            removed = before - len(self._entries)
            if removed:
                logger.debug(f"PURGED {removed} expired semantic entries")
            return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    # ------------------------------------------------------------------
    # Compatibility checks
    # ------------------------------------------------------------------

    @staticmethod
    def _fact_type_compatible(q_type: str, cached_type: str) -> bool:
        return (q_type, cached_type) not in _INCOMPATIBLE_FACT_TYPES

    @staticmethod
    def _time_sensitivity_compatible(time_sensitive: str, cached_fact_type: str) -> bool:
        """
        'current' queries must NOT reuse entries from high-churn fact types
        unless they are very fresh (handled by TTL).  For 'static' queries
        the cached fact-type doesn't matter.
        """
        if time_sensitive == "current" and cached_fact_type in ("market", "political"):
            # These change too fast; force TTL to be the gatekeeper
            # (already handled above) — allow through, TTL will reject stale
            return True
        return True  # Other combos are always acceptable at this stage

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------

    def _evict_if_needed(self) -> None:
        if len(self._entries) > self._max_size:
            # Evict oldest by creation time
            self._entries.sort(key=lambda e: e.created_at)
            removed = self._entries.pop(0)
            logger.debug(f"EVICTED (semantic LRU): {removed.canonical_query!r}")

    @staticmethod
    def _embedding_for_query(text: str, dim_hint: int | None = None) -> List[float]:
        vector = embed(text)
        if dim_hint is not None and len(vector) != dim_hint:
            # Keep backwards compatibility with older 64-d cache entries and tests.
            return mock_embedding(text, dim_hint)
        return vector
