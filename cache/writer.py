"""
Cache Write Layer
──────────────────
Translates a DecisionResult into a CacheEntry and fans it out to
the CacheRouter.

Write rules (enforced here, not in the router):
  ┌─────────────────────┬────────────────────────────────────────────┐
  │ Decision State      │ Action                                     │
  ├─────────────────────┼────────────────────────────────────────────┤
  │ VERIFIED            │ Full commit, standard TTL                  │
  │ UPDATED             │ Full commit + correction_flag=True         │
  │ CONFLICTING         │ Provisional commit, short TTL              │
  │ LOW_CONFIDENCE      │ No write                                   │
  │ UNABLE_TO_VERIFY    │ No write                                   │
  │ UNVERIFIED          │ No write                                   │
  └─────────────────────┴────────────────────────────────────────────┘
"""

from __future__ import annotations

import time
from typing import Optional

from config import CONFIG
from utils.drift_store import DriftStore
from utils.embeddings import embed
from utils.metrics import OBSERVABILITY
from utils.models import CacheEntry, DecisionResult, DecisionState, DriftRecord, QueryResult
from utils.logging import get_logger

logger = get_logger("cache.writer")


class CacheWriteLayer:

    def __init__(self, cache_router, drift_store: DriftStore | None = None) -> None:
        self._router = cache_router
        self._drift_store = drift_store

    def maybe_write(
        self,
        query_result: QueryResult,
        decision: DecisionResult,
    ) -> Optional[CacheEntry]:
        """
        Evaluate the decision state and write to cache if appropriate.
        Returns the CacheEntry if written, else None.
        """
        state = decision.state

        if state == DecisionState.UNABLE_TO_VERIFY:
            logger.info("Cache write: SKIP (UNABLE_TO_VERIFY)")
            return None

        if state == DecisionState.LOW_CONFIDENCE:
            logger.info("Cache write: SKIP (LOW_CONFIDENCE)")
            return None

        if state == DecisionState.UNVERIFIED:
            logger.info("Cache write: SKIP (UNVERIFIED)")
            return None

        source = (
            decision.evidence_used[0].source
            if decision.evidence_used
            else "draft_model"
        )

        if state == DecisionState.VERIFIED:
            entry = self._build_entry(
                query_result     = query_result,
                decision         = decision,
                source           = source,
                provisional      = False,
                correction_flag  = False,
                ttl_override     = None,
            )

        elif state == DecisionState.UPDATED:
            entry = self._build_entry(
                query_result     = query_result,
                decision         = decision,
                source           = source,
                provisional      = False,
                correction_flag  = True,
                ttl_override     = None,
            )

        elif state == DecisionState.CONFLICTING:
            entry = self._build_entry(
                query_result     = query_result,
                decision         = decision,
                source           = source,
                provisional      = True,
                correction_flag  = False,
                ttl_override     = CONFIG.cache.ttl_conflicting,
            )
        else:
            return None

        previous = self._router.peek_exact(query_result.canonical_query)
        previous = self._router.peek_exact(query_result) or previous
        if previous and self._is_drift(previous.verified_answer, entry.verified_answer):
            # Record answer changes so operators can spot knowledge drift and stale cache churn.
            self._record_drift(previous, entry, query_result)

        self._router.write(entry)
        return entry

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _build_entry(
        self,
        query_result: QueryResult,
        decision: DecisionResult,
        source: str,
        provisional: bool,
        correction_flag: bool,
        ttl_override: Optional[int],
    ) -> CacheEntry:
        ttl = ttl_override if ttl_override is not None else decision.ttl_recommendation

        return CacheEntry(
            query            = query_result.raw_query,
            canonical_query  = query_result.canonical_query,
            embedding        = embed(query_result.canonical_query),  # Use the shared semantic backend instead of the old mock cache vectors.
            verified_answer  = decision.final_answer,
            source           = source,
            trust_score      = decision.trust_score,
            ttl              = max(ttl, 60),   # minimum 60 s
            created_at       = time.time(),
            fact_type        = query_result.fact_type,
            relation_type    = query_result.relation_type,
            target_variable  = query_result.target_variable,
            correction_flag  = correction_flag,
            provisional      = provisional,
            cache_key        = self._build_cache_key(query_result),
        )

    @staticmethod
    def _build_cache_key(query_result: QueryResult) -> str:
        subject = (query_result.linked_entities.get("subject") or "").strip().lower()
        relation = (query_result.relation_type or "unknown").strip().lower()
        target = (query_result.target_variable or "unknown").strip().lower()
        scope = (query_result.time_scope or "present").strip().lower()
        canonical = query_result.canonical_query.strip().lower()
        return "||".join(part for part in [canonical, subject, relation, target, scope] if part)

    @staticmethod
    def _is_drift(old_answer: str, new_answer: str) -> bool:
        normalise = lambda text: " ".join(text.strip().lower().split())
        return normalise(old_answer) != normalise(new_answer)

    def _record_drift(
        self,
        previous: CacheEntry,
        entry: CacheEntry,
        query_result: QueryResult,
    ) -> None:
        OBSERVABILITY.incr("cache.drift.detected", fact_type=query_result.fact_type)
        logger.warning(
            f"Cache drift detected for {query_result.canonical_query!r}: "
            f"{previous.source!r} -> {entry.source!r}"
        )
        if not self._drift_store:
            return
        self._drift_store.log(DriftRecord(
            query=query_result.raw_query,
            canonical_query=query_result.canonical_query,
            old_answer=previous.verified_answer,
            new_answer=entry.verified_answer,
            old_source=previous.source,
            new_source=entry.source,
            fact_type=query_result.fact_type,
        ))
