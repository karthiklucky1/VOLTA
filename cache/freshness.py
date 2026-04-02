"""
Cache freshness policy
─────────────────────
Centralises runtime freshness decisions so the cache and decision layer use
the same notion of fresh vs soft-stale vs hard-stale.
"""

from __future__ import annotations

from dataclasses import dataclass

from config import CONFIG
from utils.models import CacheEntry, FreshnessClass, QueryResult


@dataclass(frozen=True)
class FreshnessWindow:
    fresh_for: int
    soft_stale_for: int
    hard_stale_for: int


_DEFAULT_WINDOW = FreshnessWindow(
    fresh_for=86_400,
    soft_stale_for=604_800,
    hard_stale_for=2_592_000,
)


class CacheFreshnessPolicy:
    def window_for(
        self,
        *,
        relation_type: str = "",
        fact_type: str = "",
    ) -> FreshnessWindow:
        relation_key = (relation_type or "").strip().lower()
        fact_key = (fact_type or "").strip().lower()
        if relation_key in CONFIG.cache.relation_ttl_windows:
            fresh, soft, hard = CONFIG.cache.relation_ttl_windows[relation_key]
            return FreshnessWindow(fresh_for=fresh, soft_stale_for=soft, hard_stale_for=hard)
        if fact_key in CONFIG.cache.fact_type_ttl_windows:
            fresh, soft, hard = CONFIG.cache.fact_type_ttl_windows[fact_key]
            return FreshnessWindow(fresh_for=fresh, soft_stale_for=soft, hard_stale_for=hard)
        return _DEFAULT_WINDOW

    def classify(
        self,
        *,
        age_seconds: float,
        relation_type: str = "",
        fact_type: str = "",
    ) -> FreshnessClass:
        window = self.window_for(relation_type=relation_type, fact_type=fact_type)
        if age_seconds <= window.fresh_for:
            return FreshnessClass.FRESH
        if age_seconds <= window.soft_stale_for:
            return FreshnessClass.SOFT_STALE
        return FreshnessClass.HARD_STALE

    def classify_entry(self, entry: CacheEntry) -> FreshnessClass:
        return self.classify(
            age_seconds=entry.age_seconds,
            relation_type=entry.relation_type,
            fact_type=entry.fact_type,
        )

    def classify_query_entry(
        self,
        query_result: QueryResult,
        entry: CacheEntry,
    ) -> FreshnessClass:
        relation = query_result.relation_type or entry.relation_type
        fact_type = query_result.fact_type or entry.fact_type
        return self.classify(
            age_seconds=entry.age_seconds,
            relation_type=relation,
            fact_type=fact_type,
        )

    def should_serve_direct(self, query_result: QueryResult, entry: CacheEntry) -> bool:
        return self.classify_query_entry(query_result, entry) == FreshnessClass.FRESH

    def can_ground(self, query_result: QueryResult, entry: CacheEntry) -> bool:
        return self.classify_query_entry(query_result, entry) in {
            FreshnessClass.FRESH,
            FreshnessClass.SOFT_STALE,
        }

    def ttl_for(
        self,
        *,
        fact_type: str,
        relation_type: str = "",
        commit_type: str = "full",
    ) -> int:
        window = self.window_for(relation_type=relation_type, fact_type=fact_type)
        if commit_type == "provisional":
            return min(window.soft_stale_for, CONFIG.cache.ttl_conflicting)
        return window.hard_stale_for


CACHE_FRESHNESS = CacheFreshnessPolicy()
