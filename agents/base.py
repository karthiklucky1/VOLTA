"""
Base Agent
──────────
Abstract interface all agents must implement.
Each agent returns a list of Evidence objects with a standard schema.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import List

from utils.models import Evidence, QueryResult
from utils.logging import get_logger


class BaseAgent(ABC):
    """
    Abstract base class for VOLTA evidence agents.

    Subclasses must implement `_fetch()` — the method that actually
    retrieves evidence from their source.
    """

    AGENT_ID:    str   = "base"
    TRUST_SCORE: float = 0.50

    def __init__(self) -> None:
        self._log = get_logger(f"agent.{self.AGENT_ID}")

    async def query(
        self,
        rewritten_query: str,
        query_result: QueryResult,
    ) -> List[Evidence]:
        """
        Public entry point.  Logs timing and validates output.
        """
        self._log.debug(f"Querying: {rewritten_query!r}")
        t0 = time.monotonic()

        raw = await self._fetch(rewritten_query, query_result)

        elapsed = time.monotonic() - t0
        self._log.debug(
            f"  returned {len(raw)} item(s) in {elapsed*1000:.1f}ms"
        )

        # Tag each item with this agent's ID
        for ev in raw:
            ev.agent_id = self.AGENT_ID

        return self._filter(raw)

    # ------------------------------------------------------------------
    # Subclass interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def _fetch(
        self,
        rewritten_query: str,
        query_result: QueryResult,
    ) -> List[Evidence]:
        """Return raw evidence items — may include low-quality items."""
        ...

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _make_evidence(
        self,
        text: str,
        source: str,
        confidence: float,
        raw_text: str | None = None,
        timestamp: float | None = None,
    ) -> Evidence:
        return Evidence(
            evidence_text = text,
            source        = source,
            confidence    = confidence,
            timestamp     = timestamp or time.time(),
            raw_text      = raw_text or text,  # Keep the fuller source text when available so downstream layers can reason over more than the chosen snippet.
            agent_id      = self.AGENT_ID,
        )

    def _filter(self, items: List[Evidence]) -> List[Evidence]:
        """Drop items below minimum useful confidence."""
        from config import CONFIG
        return [e for e in items if e.confidence >= CONFIG.agent.min_evidence_confidence]
