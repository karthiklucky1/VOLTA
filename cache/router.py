"""
Cache Router
────────────
Orchestrates the three-tier cache lookup and the cross-encoder reranking
step that guards the final hit decision.

Lookup order
  1. Exact cache  (O(1) hash lookup)
  2. Semantic cache  (cosine similarity)
  3. Retrieval cache  (BM25-style keyword)

After any hit, a cross-encoder reranking step validates relevance before
accepting the entry.  This prevents low-quality semantic / retrieval hits
from reaching the pipeline.

Write path
  CacheRouter.write() fans out to all three stores simultaneously.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import List, Optional, Tuple

from config import CONFIG
from utils.embeddings import backend as embedding_backend, embed, semantic_similarity
from utils.models import CacheEntry, FreshnessClass, QueryResult
from utils.helpers import keyword_overlap_score
from utils.logging import get_logger
from utils.metrics import OBSERVABILITY
from utils.redis_cache import make_cache
from .freshness import CACHE_FRESHNESS
from .exact import ExactCache
from .semantic import SemanticCache
from .retrieval import RetrievalCache

logger = get_logger("cache.router")


class CacheRouter:
    """
    Single entry point for all cache reads and writes.
    """

    def __init__(self) -> None:
        self.exact     = ExactCache(max_size=CONFIG.cache.exact_max_size)
        self.semantic  = SemanticCache(
            similarity_threshold=CONFIG.cache.semantic_similarity_threshold,
            max_size=CONFIG.cache.semantic_max_size,
        )
        self.retrieval = RetrievalCache(min_score=0.25)
        self._shared_exact = (
            make_cache(
                redis_url=getattr(CONFIG, "redis_url", ""),
                key_prefix="volta:exact:",
                l1_max_size=CONFIG.cache.exact_max_size,
            )
            if getattr(CONFIG, "redis_url", "")
            else None
        )
        self._shared_sync_batch_size = min(200, CONFIG.cache.exact_max_size)
        self._shared_sync_interval_seconds = 5.0
        self._last_shared_sync_monotonic = 0.0

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def lookup(
        self,
        query_result: QueryResult,
    ) -> Tuple[Optional[CacheEntry], str]:
        """
        Returns (entry, tier) where tier is one of:
          'exact' | 'semantic' | 'retrieval' | 'miss'
        """
        # --- Tier 1: Exact ---
        entry = self._lookup_exact(query_result)
        if (
            entry
            and self._eligible_runtime_entry(entry)
            and self._fresh_enough_for_direct_use(query_result, entry)
            and self._compatible_query_shape(query_result, entry)
            and self._cross_encoder_accept(query_result.canonical_query, entry)
        ):
            OBSERVABILITY.incr("cache.lookup.hit", tier="exact")  # Track which cache tier is serving traffic.
            logger.info(f"Cache HIT [exact]  →  {entry.canonical_query!r}")
            return entry, "exact"

        # --- Tier 2: Semantic ---
        self._maybe_sync_shared_exact()  # Pull recent verified facts from Redis before semantic/retrieval fallback.
        entry = self.semantic.get(query_result)
        if (
            entry
            and self._eligible_runtime_entry(entry)
            and self._fresh_enough_for_direct_use(query_result, entry)
            and self._compatible_query_shape(query_result, entry)
            and self._cross_encoder_accept(query_result.canonical_query, entry)
        ):
            OBSERVABILITY.incr("cache.lookup.hit", tier="semantic")  # Helps spot when semantic cache starts carrying load.
            logger.info(
                f"Cache HIT [semantic]  →  {entry.canonical_query!r}"
            )
            return entry, "semantic"

        # --- Tier 3: Retrieval ---
        entry = self.retrieval.get(query_result)
        if (
            entry
            and self._eligible_runtime_entry(entry)
            and self._fresh_enough_for_direct_use(query_result, entry)
            and self._compatible_query_shape(query_result, entry)
            and self._cross_encoder_accept(query_result.canonical_query, entry)
        ):
            OBSERVABILITY.incr("cache.lookup.hit", tier="retrieval")  # Retrieval hit rate is a good signal for cache coverage.
            logger.info(
                f"Cache HIT [retrieval]  →  {entry.canonical_query!r}"
            )
            return entry, "retrieval"

        OBSERVABILITY.incr("cache.lookup.miss")  # Miss rate is the first cache metric you want in production.
        logger.info("Cache MISS  →  all tiers exhausted")
        return None, "miss"

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def write(self, entry: CacheEntry) -> None:
        """Fan out write to all three tiers."""
        # Ensure embedding is populated before writing
        if not entry.embedding:
            entry.embedding = embed(entry.canonical_query)  # Keep cache vectors aligned with the semantic backend.
        if not entry.cache_key:
            entry.cache_key = self._cache_key_for_entry(entry)
        self.exact.put(entry)
        self._shared_exact_put(entry)
        self.semantic.put(entry)
        self.retrieval.put(entry)
        OBSERVABILITY.incr("cache.write.total", provisional=str(entry.provisional).lower())
        logger.info(
            f"Cache WRITE  →  {entry.canonical_query!r}  "
            f"ttl={entry.ttl}s  trust={entry.trust_score:.2f}  "
            f"provisional={entry.provisional}"
        )

    def peek_exact(self, query_or_key: str | QueryResult) -> Optional[CacheEntry]:
        # Drift detection needs the previous exact answer without changing cache lookup metrics.
        if isinstance(query_or_key, QueryResult):
            for key in self._exact_lookup_keys(query_or_key):
                entry = self.exact.peek(key)
                if entry is not None:
                    return entry
                entry = self._shared_exact_get(key)
                if entry is not None:
                    self.exact.put(entry)
                    return entry
            return None

        entry = self.exact.peek(query_or_key)
        if entry is not None:
            return entry
        entry = self._shared_exact_get(query_or_key)
        if entry is not None:
            self.exact.put(entry)
        return entry

    def invalidate(self, canonical_query: str) -> int:
        removed = 0
        removed += 1 if self.exact.invalidate(canonical_query) else 0
        removed += 1 if self._shared_exact_delete(canonical_query) else 0
        removed += self.semantic.invalidate(canonical_query)
        removed += self.retrieval.invalidate(canonical_query)
        if removed:
            OBSERVABILITY.incr("cache.invalidate.total")
            logger.info(f"Cache INVALIDATE  →  {canonical_query!r} removed={removed}")
        return removed

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def purge_expired(self) -> dict:
        return {
            "exact":     self.exact.purge_expired(),
            "semantic":  self.semantic.purge_expired(),
            "retrieval": self.retrieval.purge_expired(),
        }

    def sizes(self) -> dict:
        return {
            "exact":     len(self.exact),
            "semantic":  len(self.semantic),
            "retrieval": len(self.retrieval),
        }

    def grounding_context(
        self,
        query_result: QueryResult,
        limit: int = 2,
    ) -> List[CacheEntry]:
        """
        Retrieve near-miss cache entries as lightweight grounding context.
        This is intentionally looser than a cache hit because the model only
        reads the snippets; it does not serve them directly to the user.
        """
        query_key = query_result.canonical_query
        query_entities = {entity.lower() for entity in (query_result.entities or [])}
        candidates: List[tuple[float, CacheEntry]] = []

        for entry in self.exact.values_snapshot():
            if entry.is_expired or entry.canonical_query == query_key:
                continue
            if entry.provisional:
                continue  # Disputed answers are unsafe even as grounding context because they bias the draft toward unstable claims.
            if not CACHE_FRESHNESS.can_ground(query_result, entry):
                continue
            if not self._compatible_query_shape(query_result, entry, grounding=True):
                continue  # Prevent nearby-but-different relations (founder vs CEO) from biasing the draft.

            semantic_score = self._semantic_query_similarity(query_key, entry.canonical_query)
            keyword_score = keyword_overlap_score(query_key, entry.canonical_query)
            if query_entities:
                entity_hits = sum(
                    1 for entity in query_entities
                    if entity in entry.canonical_query.lower()
                    or entity in entry.verified_answer.lower()
                )
                entity_score = entity_hits / len(query_entities)
            else:
                entity_score = 0.0

            combined = 0.40 * semantic_score + 0.20 * keyword_score + 0.15 * entity_score + 0.25 * entry.trust_score
            if combined >= 0.25:
                candidates.append((combined, entry))  # Relaxed threshold lets nearby verified facts ground the draft early.

        top_entries = [
            entry for _, entry in sorted(candidates, key=lambda item: item[0], reverse=True)[:max(0, limit)]
        ]
        if top_entries:
            OBSERVABILITY.gauge("cache.grounding.count", len(top_entries))
            logger.debug(
                f"Grounding context: selected {len(top_entries)} cached snippet(s)"
            )
        return top_entries

    def _eligible_runtime_entry(self, entry: CacheEntry) -> bool:
        if entry.provisional:
            logger.debug(
                f"  cache lookup: SKIP provisional entry {entry.canonical_query!r}"
            )
            return False
        return True

    def _fresh_enough_for_direct_use(
        self,
        query_result: QueryResult,
        entry: CacheEntry,
    ) -> bool:
        freshness = CACHE_FRESHNESS.classify_query_entry(query_result, entry)
        if freshness == FreshnessClass.FRESH:
            return True
        logger.debug(
            "  cache lookup: SKIP stale entry  "
            f"freshness={freshness.value}  entry={entry.canonical_query!r}"
        )
        return False

    def _compatible_query_shape(
        self,
        query_result: QueryResult,
        entry: CacheEntry,
        grounding: bool = False,
    ) -> bool:
        query_relation = (query_result.relation_type or "unknown").lower()
        entry_relation = (entry.relation_type or "unknown").lower()
        query_target = (query_result.target_variable or "unknown").lower()
        entry_target = (entry.target_variable or "unknown").lower()
        subject = (query_result.linked_entities.get("subject", "") or "").strip().lower()

        # Relation mismatches are a hard reject for both runtime hits and
        # grounding snippets because they create high-trust wrong answers.
        if (
            query_relation != "unknown"
            and entry_relation != "unknown"
            and query_relation != entry_relation
        ):
            logger.debug(
                "  cache lookup: SKIP relation mismatch  "
                f"query_relation={query_relation}  entry_relation={entry_relation}  "
                f"entry={entry.canonical_query!r}"
            )
            return False

        # Hard-reject when scientific property sub-relations differ — boiling_point and
        # sci_formula share the same fact_type=scientific but answer completely different questions.
        _SCI_PROPERTY_RELATIONS = {
            "sci_formula", "sci_boiling_point", "sci_melting_point",
            "sci_atomic_property", "sci_physical_constant", "demographic_population",
        }
        if (
            query_relation in _SCI_PROPERTY_RELATIONS
            or entry_relation in _SCI_PROPERTY_RELATIONS
        ) and query_relation != entry_relation:
            logger.debug(
                "  cache lookup: SKIP sci-property slot mismatch  "
                f"query_relation={query_relation}  entry_relation={entry_relation}"
            )
            return False

        # Target mismatches are slightly looser for grounding, but exact/live
        # value questions should still not borrow a different answer slot.
        if (
            query_target != "unknown"
            and entry_target != "unknown"
            and query_target != entry_target
        ):
            logger.debug(
                "  cache lookup: SKIP target mismatch  "
                f"query_target={query_target}  entry_target={entry_target}  "
                f"entry={entry.canonical_query!r}"
            )
            return False

        if subject:
            canonical_lower = entry.canonical_query.lower()
            answer_lower = entry.verified_answer.lower()
            source_lower = entry.source.lower()
            if subject not in canonical_lower and subject not in answer_lower:
                logger.debug(
                    "  cache lookup: SKIP subject mismatch  "
                    f"subject={subject!r}  entry={entry.canonical_query!r}"
                )
                return False

            # Sports/live answers are especially vulnerable to cache poisoning.
            # Require the requested subject to appear in the surfaced answer, not
            # just the cached canonical query, so stale generic team pages and
            # unrelated scorecards do not get served as exact hits.
            if (
                query_relation in {"winner", "live_score"}
                and subject not in answer_lower
            ):
                logger.debug(
                    "  cache lookup: SKIP sports subject not present in answer  "
                    f"subject={subject!r}  entry={entry.canonical_query!r}"
                )
                return False

        if grounding:
            return True

        query_fact = (query_result.fact_type or "unknown").lower()
        entry_fact = (entry.fact_type or "unknown").lower()
        if (
            query_fact in {"market", "sports_live", "news_live", "political", "technology"}
            and entry_fact != "unknown"
            and query_fact != entry_fact
        ):
            logger.debug(
                "  cache lookup: SKIP fact-type mismatch  "
                f"query_fact={query_fact}  entry_fact={entry_fact}  "
                f"entry={entry.canonical_query!r}"
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Cross-encoder reranking (mock)
    # ------------------------------------------------------------------

    def _cross_encoder_accept(
        self,
        query_canonical: str,
        entry: CacheEntry,
    ) -> bool:
        """
        Mock cross-encoder that scores query ↔ cached-query relevance.
        In production: a fine-tuned cross-encoder (e.g. ms-marco-MiniLM).

        Combines:
          - Keyword Jaccard overlap between query and cached canonical
          - Trust score of the entry

        Hard rule: if both queries name specific content entities (companies,
        people, products) and those entities do NOT overlap, reject immediately.
        This prevents "Apple stock price" from serving "Microsoft stock price".
        """
        # ── Hard entity-exclusion guard ───────────────────────────────────
        # Extract content words (not stopwords) from both queries.
        # If each side has at least one unique content word and they share none,
        # the cached entry is for a different entity → hard reject.
        _STOPWORDS = {
            "what", "is", "the", "of", "a", "an", "in", "on", "at", "to",
            "for", "by", "with", "about", "how", "who", "when", "where",
            "current", "latest", "today", "price", "stock", "score",
            "capital", "ceo", "founder", "now", "right", "this", "that",
            # "news" intentionally excluded — it anchors topic matching for news queries
        }
        q_content = {
            w for w in query_canonical.lower().split()
            if w not in _STOPWORDS and len(w) > 2
        }
        e_content = {
            w for w in entry.canonical_query.lower().split()
            if w not in _STOPWORDS and len(w) > 2
        }
        if q_content and e_content and not (q_content & e_content):
            logger.debug(
                f"  cross-encoder: HARD REJECT — entity mismatch  "
                f"query_entities={q_content}  cached_entities={e_content}"
            )
            return False

        # ── Scored acceptance ─────────────────────────────────────────────
        semantic_score = self._semantic_query_similarity(query_canonical, entry.canonical_query)
        keyword_score = keyword_overlap_score(query_canonical, entry.canonical_query)
        combined      = 0.45 * semantic_score + 0.20 * keyword_score + 0.35 * entry.trust_score
        threshold     = CONFIG.cache.cross_encoder_threshold

        logger.debug(
            f"  cross-encoder: semantic={semantic_score:.3f} keyword={keyword_score:.3f}  "
            f"trust={entry.trust_score:.2f}  combined={combined:.3f}  "
            f"threshold={threshold}  accept={combined >= threshold}"
        )
        return combined >= threshold

    def _semantic_query_similarity(self, query_a: str, query_b: str) -> float:
        if embedding_backend() == "mock":
            return keyword_overlap_score(query_a, query_b)
        try:
            return semantic_similarity(query_a, query_b)
        except Exception as exc:
            logger.debug(f"  cross-encoder: semantic fallback due to {exc}")
            return keyword_overlap_score(query_a, query_b)

    def _cache_key_for_query(self, query_result: QueryResult) -> str:
        subject = (query_result.linked_entities.get("subject") or "").strip().lower()
        relation = (query_result.relation_type or "unknown").strip().lower()
        target = (query_result.target_variable or "unknown").strip().lower()
        scope = (query_result.time_scope or "present").strip().lower()
        canonical = query_result.canonical_query.strip().lower()
        return "||".join(part for part in [canonical, subject, relation, target, scope] if part)

    def _cache_key_for_entry(self, entry: CacheEntry) -> str:
        return (entry.cache_key or entry.canonical_query).strip().lower()

    def _exact_lookup_keys(self, query_result: QueryResult) -> list[str]:
        keys = [self._cache_key_for_query(query_result), query_result.canonical_query.strip().lower()]
        ordered: list[str] = []
        for key in keys:
            if key and key not in ordered:
                ordered.append(key)
        return ordered

    def _lookup_exact(self, query_result: QueryResult) -> Optional[CacheEntry]:
        for key in self._exact_lookup_keys(query_result):
            entry = self.exact.get(key)
            if entry is not None:
                return entry
            entry = self._shared_exact_get(key)
            if entry is not None:
                self._warm_local_tiers_from_entry(entry)
                return entry
        return None

    def _shared_exact_key(self, key: str) -> str:
        return key.strip().lower()

    def _shared_exact_get(self, canonical_query: str) -> Optional[CacheEntry]:
        if self._shared_exact is None:
            return None
        payload = self._shared_exact.get(self._shared_exact_key(canonical_query))
        if not payload:
            return None
        try:
            entry = CacheEntry(**json.loads(payload))
        except Exception as exc:
            logger.warning(f"Shared exact cache: failed to deserialize {canonical_query!r} ({exc})")
            return None
        if entry.is_expired:
            self._shared_exact_delete(canonical_query)
            return None
        return entry

    def _shared_exact_put(self, entry: CacheEntry) -> None:
        if self._shared_exact is None:
            return
        try:
            self._shared_exact.set(
                self._shared_exact_key(entry.effective_cache_key),
                json.dumps(asdict(entry)),
                ttl_seconds=entry.ttl,
            )
        except Exception as exc:
            logger.warning(f"Shared exact cache: failed to write {entry.canonical_query!r} ({exc})")

    def _shared_exact_delete(self, canonical_query: str) -> bool:
        if self._shared_exact is None:
            return False
        try:
            existed = self._shared_exact.exists(self._shared_exact_key(canonical_query))
            self._shared_exact.delete(self._shared_exact_key(canonical_query))
            if existed:
                return True
            if hasattr(self._shared_exact, "list_keys"):
                for key in self._shared_exact.list_keys(limit=self._shared_sync_batch_size):
                    entry = self._shared_exact_get(key)
                    if entry is None:
                        continue
                    if entry.canonical_query.strip().lower() == canonical_query.strip().lower():
                        self._shared_exact.delete(self._shared_exact_key(key))
                        return True
            return bool(existed)
        except Exception as exc:
            logger.warning(f"Shared exact cache: failed to invalidate {canonical_query!r} ({exc})")
            return False

    def _maybe_sync_shared_exact(self, force: bool = False) -> None:
        if self._shared_exact is None or not hasattr(self._shared_exact, "list_keys"):
            return
        now = time.monotonic()
        if not force and (now - self._last_shared_sync_monotonic) < self._shared_sync_interval_seconds:
            return

        synced = 0
        try:
            for key in self._shared_exact.list_keys(limit=self._shared_sync_batch_size):
                entry = self._shared_exact_get(key)
                if entry is None:
                    continue
                local = self.exact.peek(entry.effective_cache_key)
                if local is not None and local.created_at >= entry.created_at:
                    continue
                self._warm_local_tiers_from_entry(entry, replace_existing=local is not None)
                synced += 1
        finally:
            self._last_shared_sync_monotonic = now
        if synced:
            logger.debug(f"Shared exact cache: warmed {synced} entry(s) into local semantic/retrieval tiers")

    def _warm_local_tiers_from_entry(self, entry: CacheEntry, replace_existing: bool = False) -> None:
        # Upsert all local tiers from the Redis-backed exact cache so semantic and retrieval
        # reuse the same verified facts across workers and after restarts.
        self.exact.put(entry)
        if not entry.provisional:
            if replace_existing:
                self.semantic.invalidate(entry.canonical_query)
            self.semantic.put(entry)
            if replace_existing:
                self.retrieval.invalidate(entry.canonical_query)
            self.retrieval.put(entry)
