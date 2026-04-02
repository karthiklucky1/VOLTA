"""
Retrieval Cache
───────────────
A keyword / BM25-style index over cached answers.  Used as a third-tier
fallback when exact and semantic caches miss but there may be a partial
overlap in entities or fact claims.

Production replacement: Elasticsearch / OpenSearch.
Mock implementation: inverted index with TF-IDF-like scoring.
"""

from __future__ import annotations

import math
import re
import time
import threading
from collections import defaultdict
from typing import Dict, List, Optional, Set

from utils.models import CacheEntry, QueryResult
from utils.logging import get_logger

logger = get_logger("cache.retrieval")

_STOP_WORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "of", "in", "on", "at", "to", "for", "and", "or", "not",
    "what", "who", "how", "when", "where", "which",
}


def _tokenise(text: str) -> List[str]:
    tokens = re.findall(r"\b[a-z0-9]+\b", text.lower())
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]


class RetrievalCache:
    """
    TF-IDF-style inverted index over CacheEntry.verified_answer and
    canonical_query fields.
    """

    def __init__(self, min_score: float = 0.25) -> None:
        self._entries: List[CacheEntry] = []
        self._index: Dict[str, List[int]] = defaultdict(list)   # token → entry indices
        self._min_score = min_score
        self._lock = threading.RLock()  # Keep index and entry list in sync under concurrent access.

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, query_result: QueryResult) -> Optional[CacheEntry]:
        q_tokens = _tokenise(query_result.canonical_query)
        if not q_tokens:
            return None

        # Score all entries by BM25-lite
        scores: Dict[int, float] = defaultdict(float)
        with self._lock:
            n_docs = len(self._entries)
            if n_docs == 0:
                return None

            for token in q_tokens:
                postings = self._index.get(token, [])
                idf = math.log((n_docs + 1) / (len(postings) + 1)) + 1
                for idx in postings:
                    scores[idx] += idf

            if not scores:
                logger.debug("MISS (retrieval): no token overlap")
                return None

            # Pick best scoring non-expired entry
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            for idx, score in ranked:
                if idx >= len(self._entries):
                    continue
                entry = self._entries[idx]
                if entry.is_expired:
                    continue
                normalised = score / (len(q_tokens) * 2)  # rough normalisation
                if normalised >= self._min_score:
                    logger.debug(
                        f"HIT (retrieval): score={normalised:.3f}  "
                        f"cached={entry.canonical_query!r}  "
                        f"ttl_remaining={entry.expires_at - time.time():.0f}s"
                    )
                    return entry

        logger.debug(f"MISS (retrieval): best score below threshold {self._min_score}")
        return None

    def put(self, entry: CacheEntry) -> None:
        with self._lock:
            idx = len(self._entries)
            self._entries.append(entry)

            # Index tokens from both the query and the answer
            combined = entry.canonical_query + " " + entry.verified_answer
            for token in set(_tokenise(combined)):
                self._index[token].append(idx)

            logger.debug(f"WRITE (retrieval): {entry.canonical_query!r}")

    def invalidate(self, canonical_query: str) -> int:
        key = canonical_query.strip().lower()
        with self._lock:
            before = len(self._entries)
            self._entries = [
                entry for entry in self._entries
                if entry.canonical_query.strip().lower() != key
            ]
            if len(self._entries) == before:
                return 0

            self._index = defaultdict(list)
            for new_idx, entry in enumerate(self._entries):
                combined = entry.canonical_query + " " + entry.verified_answer
                for token in set(_tokenise(combined)):
                    self._index[token].append(new_idx)

        removed = before - len(self._entries)
        logger.debug(f"INVALIDATED (retrieval): {key!r} removed={removed}")
        return removed

    def purge_expired(self) -> int:
        # Rebuild index after purge (simpler than patching postings lists)
        with self._lock:
            before  = len(self._entries)
            valid   = [(i, e) for i, e in enumerate(self._entries) if not e.is_expired]
            if len(valid) == before:
                return 0

            self._entries = [e for _, e in valid]
            self._index   = defaultdict(list)
            for new_idx, entry in enumerate(self._entries):
                combined = entry.canonical_query + " " + entry.verified_answer
                for token in set(_tokenise(combined)):
                    self._index[token].append(new_idx)

            removed = before - len(self._entries)
            logger.debug(f"PURGED {removed} expired retrieval entries  (index rebuilt)")
            return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
