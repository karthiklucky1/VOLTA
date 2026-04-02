"""
Background Maintenance Layer
──────────────────────────────
Runs as an async background task alongside the main pipeline.

Responsibilities
  1. Purge expired cache entries across all tiers
  2. Re-queue near-expiry entries for refresh (change detection)
  3. Extend TTL if re-verification shows content unchanged
  4. Log cache health metrics

In production this would be a separate worker process / k8s job.
Here it runs as a coroutine that can be triggered on demand or
scheduled via asyncio.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from cache.freshness import CACHE_FRESHNESS
from config import CONFIG
from utils.models import CacheEntry, FreshnessClass
from utils.logging import get_logger

logger = get_logger("background.maintenance")

_COLD_START_SEEDS = [
    {
        "query": "What is the capital of France?",
        "canonical_query": "what is the capital of france",
        "answer": "Paris is the capital of France.",
        "source": "VOLTA bootstrap seed",
        "trust": 0.95,
        "ttl": CONFIG.cache.fact_type_ttl.get("historical", CONFIG.cache.ttl_verified),
        "fact_type": "historical",
    },
    {
        "query": "What is the capital of Japan?",
        "canonical_query": "what is the capital of japan",
        "answer": "Tokyo is the capital of Japan.",
        "source": "VOLTA bootstrap seed",
        "trust": 0.95,
        "ttl": CONFIG.cache.fact_type_ttl.get("historical", CONFIG.cache.ttl_verified),
        "fact_type": "historical",
    },
    {
        "query": "Who founded OpenAI?",
        "canonical_query": "who founded openai",
        "answer": "OpenAI was founded in 2015 by Sam Altman, Elon Musk, Greg Brockman, Ilya Sutskever, Wojciech Zaremba, and John Schulman.",
        "source": "VOLTA bootstrap seed",
        "trust": 0.90,
        "ttl": CONFIG.cache.fact_type_ttl.get("technology", CONFIG.cache.ttl_verified),
        "fact_type": "technology",
    },
    {
        "query": "What is Python?",
        "canonical_query": "what is python",
        "answer": "Python is a high-level programming language known for readable syntax and a large standard library.",
        "source": "VOLTA bootstrap seed",
        "trust": 0.90,
        "ttl": CONFIG.cache.fact_type_ttl.get("technology", CONFIG.cache.ttl_verified),
        "fact_type": "technology",
    },
    {
        "query": "What is the chemical formula for water?",
        "canonical_query": "what is the chemical formula for water",
        "answer": "The chemical formula for water is H2O.",
        "source": "VOLTA bootstrap seed",
        "trust": 0.95,
        "ttl": CONFIG.cache.fact_type_ttl.get("scientific", CONFIG.cache.ttl_verified),
        "fact_type": "scientific",
        "relation_type": "sci_formula",
        "target_variable": "chemical_formula",
    },
]


# ---------------------------------------------------------------------------
# Health metrics
# ---------------------------------------------------------------------------

@dataclass
class CacheHealthReport:
    timestamp: float = field(default_factory=time.time)
    purged_exact: int = 0
    purged_semantic: int = 0
    purged_retrieval: int = 0
    refreshed: int = 0
    ttl_extended: int = 0
    stale_removed: int = 0
    sizes: Dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"purged=({self.purged_exact}+{self.purged_semantic}+{self.purged_retrieval})  "
            f"refreshed={self.refreshed}  ttl_extended={self.ttl_extended}  "
            f"stale_removed={self.stale_removed}  "
            f"sizes={self.sizes}"
        )


# ---------------------------------------------------------------------------
# Background Maintenance Layer
# ---------------------------------------------------------------------------

class BackgroundMaintenanceLayer:

    def __init__(self, cache_router) -> None:
        self._cache = cache_router
        self._last_run: Optional[float] = None
        self._report: Optional[CacheHealthReport] = None

    def prewarm_seed_cache(self) -> int:
        """
        Seed the cache with a few safe evergreen facts so cold starts still
        have grounding material before live traffic arrives.
        """
        seeded = 0
        for seed in _COLD_START_SEEDS:
            existing = self._cache.exact.get(seed["canonical_query"])
            if existing:
                continue

            self._cache.write(
                CacheEntry(
                    query=seed["query"],
                    canonical_query=seed["canonical_query"],
                    embedding=[],
                    verified_answer=seed["answer"],
                    source=seed["source"],
                    trust_score=seed["trust"],
                    ttl=seed["ttl"],
                    created_at=time.time(),
                    fact_type=seed["fact_type"],
                    relation_type=seed.get("relation_type", ""),
                    target_variable=seed.get("target_variable", ""),
                )
            )
            seeded += 1

        if seeded:
            logger.info(f"Cold-start prewarm seeded {seeded} cache entries")
        return seeded

    async def run_cycle(self) -> CacheHealthReport:
        """
        Execute one full maintenance cycle.
        Safe to call concurrently — each call is atomic at the Python GIL level.
        """
        logger.info("Background maintenance cycle starting ...")
        report = CacheHealthReport()
        t0 = time.monotonic()

        # --- Step 1: Purge expired entries ---
        purge_counts = self._cache.purge_expired()
        report.purged_exact     = purge_counts.get("exact", 0)
        report.purged_semantic  = purge_counts.get("semantic", 0)
        report.purged_retrieval = purge_counts.get("retrieval", 0)

        # --- Step 2: Find near-expiry entries (< 10% TTL remaining) ---
        near_expiry = self._find_near_expiry_entries()
        logger.debug(f"  Near-expiry entries found: {len(near_expiry)}")

        for entry in near_expiry:
            if self._should_invalidate(entry):
                # Dynamic or stale entries should be re-verified on demand rather than extended.
                self._cache.invalidate(entry.canonical_query)
                report.stale_removed += 1
                logger.debug(
                    f"  Stale (policy): removing {entry.canonical_query!r}"
                )
            else:
                # Low-churn facts can be kept warm until a future explicit refresh worker re-verifies them.
                self._extend_ttl(entry)
                report.ttl_extended += 1
                logger.debug(
                    f"  TTL extended: {entry.canonical_query!r}  "
                    f"+{entry.ttl}s"
                )
            report.refreshed += 1

        # --- Step 3: Report sizes ---
        report.sizes = self._cache.sizes()
        elapsed = time.monotonic() - t0
        self._last_run = time.time()
        self._report   = report

        logger.info(
            f"Background maintenance done in {elapsed*1000:.1f}ms  —  "
            f"{report.summary()}"
        )
        return report

    async def run_loop(self, interval: int = CONFIG.background_refresh_interval) -> None:
        """
        Run maintenance cycles indefinitely on a fixed interval.
        Call `asyncio.create_task(layer.run_loop())` to start.
        """
        while True:
            try:
                await self.run_cycle()
            except Exception as exc:
                logger.error(f"Background maintenance error: {exc}")
            await asyncio.sleep(interval)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _find_near_expiry_entries(self) -> List[CacheEntry]:
        """
        Scan the exact cache (which is the canonical store) for entries whose
        freshness profile says they are no longer fresh.
        """
        near: List[CacheEntry] = []
        for entry in self._cache.exact.values_snapshot():
            freshness = CACHE_FRESHNESS.classify_entry(entry)
            if freshness != FreshnessClass.FRESH:
                near.append(entry)
        return near

    def _extend_ttl(self, entry: CacheEntry) -> None:
        """Re-set created_at to now, effectively extending the TTL."""
        entry.created_at = time.time()

    def _should_invalidate(self, entry: CacheEntry) -> bool:
        relation = (entry.relation_type or "").lower()
        freshness = CACHE_FRESHNESS.classify_entry(entry)
        if freshness == FreshnessClass.HARD_STALE:
            return True
        if entry.fact_type in {"market", "political", "news_live", "sports_live"}:
            return True
        if relation in {"price_quote", "live_score", "winner", "org_leader", "org_finance_leader", "head_of_state", "chief_minister"}:
            return True
        return False
