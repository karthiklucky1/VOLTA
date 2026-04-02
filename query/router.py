"""
VOLTA Query Router
──────────────────
Decides which processing path a query takes BEFORE the main pipeline runs.

5 Paths:
  VOLTA        → full verification pipeline (factual, live, current data)
  CODING       → community verification path (code questions)
  PERSONAL     → clarification + guideline alignment (diet, career, advice)
  CREATIVE     → generation only, community rating (poems, stories, ideas)
  CONVERSATIONAL → direct LLM, no agents, instant response (chat)

The router reads the QueryResult from the Understanding Layer and
outputs a QueryPath enum value. The pipeline switches behaviour accordingly.
"""

from __future__ import annotations

from utils.models import QueryResult, QueryPath
from utils.logging import get_logger

logger = get_logger("query.router")

_CONVERSATIONAL_PATTERNS = {
    "hi", "hello", "hello there", "hey", "good morning", "good afternoon",
    "good evening", "thanks", "thank you", "how are you", "what's up",
    "whats up", "who are you", "what can you do",
}


class QueryRouter:
    """
    Stateless router — takes a QueryResult, returns a QueryPath.
    Called after Query Understanding, before cache lookup.
    """

    def route(self, query_result: QueryResult) -> QueryPath:
        query_class = query_result.query_class
        fact_type   = query_result.fact_type
        time_sens   = query_result.time_sensitive
        raw_lower   = (query_result.raw_query or "").strip().lower().rstrip("?!.")

        # ── CODING path ──────────────────────────────────────────────
        # Coding questions need community verification, not web agents
        if query_class == "code":
            logger.debug("Router → CODING (community verification path)")
            return QueryPath.CODING

        # ── PERSONAL path ────────────────────────────────────────────
        # Personal advice needs clarification first, then guideline check
        if query_class == "personal":
            logger.debug("Router → PERSONAL (clarification + guideline alignment)")
            return QueryPath.PERSONAL

        # ── CREATIVE path ────────────────────────────────────────────
        # Creative queries have no ground truth — generation only
        if query_class == "creative":
            logger.debug("Router → CREATIVE (generation only)")
            return QueryPath.CREATIVE

        # ── CONVERSATIONAL path ──────────────────────────────────────
        # Restrict this fast path to obvious small talk. Generic factual
        # questions like "Who invented the telephone?" must still go through
        # VOLTA even if the lightweight NER misses entities.
        if (
            raw_lower in _CONVERSATIONAL_PATTERNS
            or any(raw_lower.startswith(pattern + " ") for pattern in ("hi", "hello", "thanks", "thank you"))
        ):
            logger.debug("Router → CONVERSATIONAL (direct LLM, no agents)")
            return QueryPath.CONVERSATIONAL

        # ── VOLTA path (default) ─────────────────────────────────────
        # Everything else: factual, opinion, multi_hop, live data, news, sports
        logger.debug(
            f"Router → VOLTA  "
            f"(class={query_class}, fact_type={fact_type}, time={time_sens})"
        )
        return QueryPath.VOLTA
