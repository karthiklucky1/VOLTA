"""
VOLTA Pipeline v2
──────────────────
The top-level pipeline that wires all layers together.

Flow:
  0.  Query Router          → which of 5 paths to take
  1.  Query Understanding
  2.  Pre-Answer Gate
  3.  Cache Router
  4.  Draft Model
  5.  Post-Answer Gate
  6.  Verification Orchestrator (agents: Wikipedia / API / DDG)
  7.  Evidence Processing
  8.  Decision Layer
  9.  UI State Manager
  10. Cache Write
  11. Feedback Store

Paths:
  VOLTA        → full pipeline above (factual, live, news, sports)
  CODING       → LLM + community verification (no web agents)
  PERSONAL     → LLM + guideline alignment check
  CREATIVE     → LLM only, community rating
  CONVERSATIONAL → direct LLM, instant, no agents
"""

from __future__ import annotations

import asyncio
import difflib
import json
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Optional

# Core layers
from query.understanding import QueryUnderstandingLayer
from query.router import QueryRouter
from cache.router import CacheRouter
from cache.writer import CacheWriteLayer
from community.verification import CommunityVerificationLayer
from user.identity import UserIdentityLayer
from user.personal_store import PersonalStore
from user.context_injector import ContextInjector
from user.store_decision import StoreDecisionLayer
from user.coins import CoinsLayer
from validation.input_guard import InputGuard
from alerts.telegram import ALERT_MANAGER, send_alert
# ── Model selection ──────────────────────────────────────────────────────
# Set VOLTA_USE_REAL_MODEL=1 (or true/yes) in your environment / .env file
# to swap in the local mini-GPT adapter instead of the cloud draft model.
USE_REAL_MODEL = os.getenv("VOLTA_USE_REAL_MODEL", "0").strip().lower() in {"1", "true", "yes"}

if USE_REAL_MODEL:
    from model.minigpt_adapter import MiniGPTAdapter as DraftModelLayer
else:
    from model.draft_model import DraftModelLayer
from verification.pre_gate import PreAnswerVerificationGate
from verification.post_gate import PostAnswerConfidenceGate
from verification.orchestrator import VerificationOrchestrator, VerificationRunResult
from verification.policy import POLICY_ENGINE
from verification.truth_engine import TruthEngine
from agents.agent_a import AgentA
from agents.agent_b import AgentB
from agents.agent_c import AgentC
from agents.auditor import AUDITOR, AuditReport
from evidence.processor import EvidenceProcessor
from decision.layer import DecisionLayer
from ui.state_manager import UIStateManager
from background.maintenance import BackgroundMaintenanceLayer
from utils.drift_store import DriftStore
from utils.feedback_store import FeedbackStore
from utils.embeddings import backend as embedding_backend, semantic_similarity
from utils.helpers import keyword_overlap_score
from utils.models import (
    DecisionResult, DecisionState, DraftAnswer, FeedbackRecord,
    QueryResult, VerificationMode, QueryPath, Evidence,
)
# DecisionState.SPECULATIVE is used by the verifiability routing below
_SPECULATIVE_STATE = DecisionState.SPECULATIVE
_REASONING_STATE   = DecisionState.REASONING_SHOWN
from utils.logging import get_logger, log_separator
from utils.metrics import OBSERVABILITY
from utils.redis_rate_limiter import make_rate_limiter
from utils.trust_store import AdaptiveTrustStore
from config import CONFIG

logger = get_logger("pipeline")


@dataclass
class PipelineResult:
    query: str
    # Optional because rejection paths (input guard, rate-limit) return before
    # query understanding runs — callers must guard against None before accessing
    # query_result fields.
    query_result: Optional[QueryResult]
    verification_mode: VerificationMode
    draft: DraftAnswer
    decision: DecisionResult
    cache_tier: str          # exact | semantic | retrieval | miss
    served_from_cache: bool
    latency_ms: float
    audit_report: Optional[AuditReport] = None   # populated on VOLTA path (non-cache)


# Maximum number of (user_id, canonical_query) pairs kept in the in-process
# recent-results ledger.  Oldest entries are evicted when the limit is reached,
# preventing unbounded memory growth in long-running deployments.
_RECENT_RESULTS_MAXSIZE = 10_000


class VOLTAPipeline:
    """
    Single entry point for running queries through VOLTA.
    Instantiate once; call `run()` per query.
    """

    def __init__(self) -> None:
        logger.info("Initialising VOLTA pipeline v2 ...")

        # Shared infrastructure
        self.cache         = CacheRouter()
        self.drift         = DriftStore(CONFIG.drift_store_path)
        self.cache_writer  = CacheWriteLayer(self.cache, drift_store=self.drift)
        self.feedback      = FeedbackStore(CONFIG.feedback_store_path)
        self.trust         = AdaptiveTrustStore(CONFIG.trust_store_path)
        self.rate_limiter  = make_rate_limiter(getattr(CONFIG, "redis_url", ""))  # Use Redis when available so limits hold across workers.
        # OrderedDict so we can do O(1) LRU eviction: oldest entry is always first.
        self._recent_results: OrderedDict[tuple[str, str], dict] = OrderedDict()
        self._recent_results_lock = threading.RLock()  # Keep recent answer metadata aligned across concurrent users.

        # Safety
        self.guard         = InputGuard()

        # User layers
        self.identity      = UserIdentityLayer()
        self.personal      = PersonalStore()
        self.ctx_injector  = ContextInjector(self.personal)
        self.store_decision= StoreDecisionLayer(self.personal)
        self.coins         = CoinsLayer(self.identity)

        # Pipeline layers
        self.query_layer   = QueryUnderstandingLayer()
        self.query_router  = QueryRouter()
        self.community     = CommunityVerificationLayer()
        self.draft_model   = DraftModelLayer()
        self.pre_gate      = PreAnswerVerificationGate()
        self.post_gate     = PostAnswerConfidenceGate()
        self.agent_a       = AgentA()
        self.agent_b       = AgentB()
        self.agent_c       = AgentC()
        self.orchestrator  = VerificationOrchestrator(self.agent_a, self.agent_b, self.agent_c)
        self.truth_engine  = TruthEngine()
        self.ev_processor  = EvidenceProcessor()
        self.decision      = DecisionLayer(self.trust)
        self.ui            = UIStateManager()
        self.background    = BackgroundMaintenanceLayer(self.cache)
        if CONFIG.cold_start_prewarm_enabled:
            self.background.prewarm_seed_cache()  # Seed a few evergreen facts so RAG has context on a fresh boot.

        logger.info("VOLTA pipeline v2 ready.")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Multi-query detection and splitting
    # ------------------------------------------------------------------

    _MULTI_QUERY_SPLIT_RE = re.compile(
        r"""
        (?:                        # option 1: numbered list item
            (?:^|\n)\s*\d+[.)]\s+  #   "1. " or "1) " at line start
        )
        |                          # option 2: question mark followed by
        (?:                        #   whitespace + uppercase letter
            \?\s+(?=[A-Z])         #   "...GDP?\nWho won..."
        )
        """,
        re.VERBOSE,
    )

    @staticmethod
    def _split_multi_query(raw: str) -> list[str]:
        """
        Split a raw input string into individual questions when the user sends
        multiple questions in one prompt.  Returns a list of stripped, non-empty
        strings.  If the input is a single question, returns [raw].

        Handles:
          • "Q1? Q2? Q3?"  (question-mark + space + uppercase)
          • "1. Q1 2. Q2"  (numbered list, period or paren)
          • "Q1\\nQ2\\nQ3" (one question per line)
        """
        raw = raw.strip()

        # Strategy 1: numbered list — handles both newline-prefixed and
        # inline forms: "1. Q1\n2. Q2" and "1. Q1  2. Q2"
        numbered = re.split(r"(?:(?:^|\n|\s{2,})|(?<=\?))\s*\d+[.)]\s+", raw)
        numbered = [s.strip() for s in numbered if s.strip()]
        if len(numbered) > 1:
            return numbered

        # Strategy 2: question-mark boundary  "...GDP?  Who won..."
        parts = re.split(r"\?\s+(?=[A-Z])", raw)
        parts = [p.strip().rstrip("?") + ("?" if not p.strip().endswith("?") else "")
                 for p in parts if p.strip()]
        # Re-attach the ? that was consumed by the split
        parts = [p if p.endswith("?") else p for p in parts]
        if len(parts) > 1:
            return [p.strip() for p in parts if p.strip()]

        # Strategy 3: one question per newline
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(lines) > 1 and all(len(l) > 5 for l in lines):
            return lines

        return [raw]

    async def run(self, raw_query: str, user_id: Optional[str] = None) -> PipelineResult:
        """
        Public entry point.  Transparently handles multi-question inputs:
        each sub-question is run through the full pipeline in parallel and
        the results are merged into a single PipelineResult so the caller
        needs no changes.
        """
        sub_queries = self._split_multi_query(raw_query)
        if len(sub_queries) > 1:
            logger.info(
                f"Multi-query detected: {len(sub_queries)} sub-questions "
                f"— running in parallel"
            )
            try:
                results = await asyncio.gather(
                    *[self._safe_run_inner(q, user_id) for q in sub_queries],
                    return_exceptions=False,
                )
                return self._merge_results(raw_query, list(results))
            except Exception as exc:
                OBSERVABILITY.incr("pipeline.query.crash")
                import traceback
                send_alert(
                    level     = "CRITICAL",
                    component = "pipeline",
                    message   = "Unhandled exception in multi-query run()",
                    context   = traceback.format_exc()[-500:],
                )
                logger.exception(f"Pipeline crash on multi-query {raw_query!r}: {exc}")
                raise

        try:
            return await self._run_inner(raw_query, user_id)
        except Exception as exc:
            OBSERVABILITY.incr("pipeline.query.crash")
            import traceback
            send_alert(
                level     = "CRITICAL",
                component = "pipeline",
                message   = f"Unhandled exception in run() — query dropped",
                context   = traceback.format_exc()[-500:],
            )
            logger.exception(f"Pipeline crash on query {raw_query!r}: {exc}")
            raise

    async def _safe_run_inner(self, raw_query: str, user_id: Optional[str]) -> PipelineResult:
        """Wrapper around _run_inner that never raises — returns a best-effort
        UNABLE_TO_VERIFY result on crash so one failed sub-question doesn't
        kill the whole multi-query response."""
        try:
            return await self._run_inner(raw_query, user_id)
        except Exception as exc:
            logger.error(f"Sub-query failed: {raw_query!r} — {exc}")
            from utils.models import DecisionState, DecisionResult, DraftAnswer, VerificationMode
            _dummy_draft = DraftAnswer(
                text=f"Unable to answer: {raw_query}",
                token_probs=[],
                sequence_confidence=0.1,
                entropy_score=1.0,
            )
            _dummy_decision = DecisionResult(
                state=DecisionState.UNABLE_TO_VERIFY,
                final_answer=f"Unable to answer: {raw_query}",
                original_draft="",
                trust_score=0.0,
                ttl_recommendation=0,
                commit_type="none",
                warning_note=str(exc),
            )
            return PipelineResult(
                query=raw_query,
                query_result=None,
                verification_mode=VerificationMode.SKIP,
                draft=_dummy_draft,
                decision=_dummy_decision,
                cache_tier="miss",
                served_from_cache=False,
                latency_ms=0.0,
            )

    def _merge_results(self, original_query: str, results: list[PipelineResult]) -> PipelineResult:
        """
        Combine N per-question PipelineResults into one.

        Merging rules:
          final_answer  — numbered list "1. [A1]  2. [A2]  ..."
          trust_score   — minimum across all sub-results (conservative)
          state         — worst state by priority ordering
          latency_ms    — wall-clock max (parallel run, so dominated by slowest)
          evidence_used — union of all evidence lists
          cache         — miss unless ALL sub-results were cache hits
        """
        from utils.models import DecisionState, DecisionResult, DraftAnswer, VerificationMode

        # State priority (worst first — lower index = worse)
        _STATE_PRIORITY = [
            DecisionState.LOW_CONFIDENCE,
            DecisionState.CONFLICTING,
            DecisionState.STALE_UNVERIFIED,
            DecisionState.UNABLE_TO_VERIFY,
            DecisionState.UNVERIFIED,
            DecisionState.SPECULATIVE,
            DecisionState.UPDATED,
            DecisionState.VERIFIED,
        ]

        def _state_rank(s: DecisionState) -> int:
            try:
                return _STATE_PRIORITY.index(s)
            except ValueError:
                return -1   # unknown states rank lowest

        numbered_answers = "\n".join(
            f"{i+1}. {r.decision.final_answer}" for i, r in enumerate(results)
        )

        worst_result = min(results, key=lambda r: _state_rank(r.decision.state))
        min_trust    = min(r.decision.trust_score for r in results)
        max_latency  = max(r.latency_ms for r in results)
        all_evidence = [ev for r in results for ev in (r.decision.evidence_used or [])]
        all_cached   = all(r.served_from_cache for r in results)
        cache_tier   = results[0].cache_tier if all_cached else "miss"

        merged_decision = DecisionResult(
            state              = worst_result.decision.state,
            final_answer       = numbered_answers,
            original_draft     = numbered_answers,
            trust_score        = min_trust,
            ttl_recommendation = min(r.decision.ttl_recommendation for r in results),
            commit_type        = "none" if any(r.decision.commit_type == "none" for r in results) else "provisional",
            evidence_used      = all_evidence,
            warning_note       = worst_result.decision.warning_note,
        )

        merged_draft = DraftAnswer(
            text               = numbered_answers,
            token_probs        = [],
            sequence_confidence= min_trust,
            entropy_score      = max(r.draft.entropy_score for r in results),
        )

        logger.info(
            f"Multi-query merge: {len(results)} results → "
            f"state={merged_decision.state.value}  trust={min_trust:.2f}"
        )

        return PipelineResult(
            query              = original_query,
            query_result       = worst_result.query_result,
            verification_mode  = worst_result.verification_mode,
            draft              = merged_draft,
            decision           = merged_decision,
            cache_tier         = cache_tier,
            served_from_cache  = all_cached,
            latency_ms         = max_latency,
        )

    async def _run_inner(self, raw_query: str, user_id: Optional[str] = None) -> PipelineResult:
        t0 = time.monotonic()
        OBSERVABILITY.incr("pipeline.query.total")  # Total query volume anchors every rate-based metric.

        log_separator(logger, f"QUERY: {raw_query}")

        # ── Step 0: Input Validation ──────────────────────────────────
        guard_result = self.guard.check(raw_query)
        if not guard_result.is_valid:
            OBSERVABILITY.incr("pipeline.query.rejected")  # Input rejection rate helps catch abuse or broken clients.
            logger.warning(f"Input rejected: {guard_result.error_message}")
            # Return a fast rejection result — no LLM, no agents, no DB writes
            reject_draft    = DraftAnswer("", [], 0.0, 0.0)
            reject_decision = DecisionResult(
                state              = DecisionState.UNABLE_TO_VERIFY,
                final_answer       = guard_result.error_message,
                original_draft     = "",
                trust_score        = 0.0,
                ttl_recommendation = 0,
                commit_type        = "none",
            )
            logger.warning(f"Rejected query returned to caller: {guard_result.error_message}")
            return PipelineResult(
                query             = raw_query,
                query_result      = None,
                verification_mode = VerificationMode.SKIP,
                draft             = reject_draft,
                decision          = reject_decision,
                cache_tier        = "none",
                served_from_cache = False,
                latency_ms        = (time.monotonic() - t0) * 1000,
            )
        # Use the sanitized query from here on
        raw_query = guard_result.sanitized_query

        # ── Step 1: User Identity ────────────────────────────────────
        profile = self.identity.get_or_create(user_id)
        request_limit, user_tier = self._request_budget_for(profile.coins)
        limit_result = self.rate_limiter.check(
            profile.user_id,
            request_limit,
            CONFIG.reliability.rate_limit_window_seconds,
        )
        if not limit_result.allowed:
            OBSERVABILITY.incr("pipeline.query.rate_limited", tier=user_tier)
            retry_after = max(1, math.ceil(limit_result.retry_after_seconds))
            logger.warning(
                f"Rate limit exceeded for {profile.user_id[:8]}... "
                f"tier={user_tier} retry_after={retry_after}s"
            )
            # Shed load before any LLM or agent work fans this one request into several upstream calls.
            rate_limited_draft = DraftAnswer("", [], 0.0, 0.0)
            rate_limited_decision = DecisionResult(
                state=DecisionState.UNABLE_TO_VERIFY,
                final_answer=(
                    f"Rate limit reached for your current access tier. "
                    f"Please retry in {retry_after} seconds."
                ),
                original_draft="",
                trust_score=0.0,
                ttl_recommendation=0,
                commit_type="none",
                warning_note=(
                    f"Allowed {request_limit} requests per "
                    f"{CONFIG.reliability.rate_limit_window_seconds}s window."
                ),
            )
            logger.warning(f"Rate-limited query returned to caller: {rate_limited_decision.final_answer}")
            return PipelineResult(
                query=raw_query,
                query_result=None,
                verification_mode=VerificationMode.SKIP,
                draft=rate_limited_draft,
                decision=rate_limited_decision,
                cache_tier="none",
                served_from_cache=False,
                latency_ms=(time.monotonic() - t0) * 1000,
            )
        self.identity.increment_queries(profile.user_id)
        logger.info(f"User: {profile.user_id[:8]}... coins={profile.coins}")
        user_preferences = self.get_user_preferences(profile.user_id)

        # ── Step 1: Query Understanding ──────────────────────────────
        query_result = self.query_layer.process(raw_query)

        # ── Step 1b: Personal Context Injection ──────────────────────
        personal_context = self.ctx_injector.build_context(
            profile.user_id, query_result
        )
        if personal_context:
            logger.info(f"Personal context injected ({len(personal_context)} chars)")

        # ── Step 1c: Query Router — pick the right path ──────────────
        query_path = self.query_router.route(query_result)
        logger.info(f"Query path: {query_path.value.upper()}")

        # ── Specialised paths — bypass main VOLTA pipeline ───────────
        if query_path == QueryPath.CODING:
            return await self._run_coding_path(raw_query, query_result, t0, profile.user_id)
        if query_path == QueryPath.PERSONAL:
            return await self._run_personal_path(raw_query, query_result, t0, profile.user_id)
        if query_path == QueryPath.CREATIVE:
            return await self._run_creative_path(raw_query, query_result, t0, profile.user_id)
        if query_path == QueryPath.CONVERSATIONAL:
            return await self._run_conversational_path(raw_query, query_result, t0, profile.user_id)

        # ── VOLTA path (full pipeline) ────────────────────────────────
        cached_runtime_entry = self.cache.peek_exact(query_result)
        policy_decision = POLICY_ENGINE.pre_decide(query_result, cached_runtime_entry)
        pre_mode = policy_decision.mode
        if user_preferences["strict_mode"] and pre_mode != VerificationMode.VERIFY_FIRST:
            pre_mode = VerificationMode.VERIFY_FIRST  # Strict users always pay the verification cost for factual answers.
            policy_decision.mode = VerificationMode.VERIFY_FIRST
            policy_decision.reasons.append("strict_mode")
            logger.info("Strict mode forced VERIFY_FIRST")

        # ── Step 3: Cache Router ─────────────────────────────────────
        cached_entry, cache_tier = self.cache.lookup(query_result)
        if cached_entry and not self._allow_cached_entry(cached_entry.source, user_preferences):
            OBSERVABILITY.incr("pipeline.cache.preference_skip")
            logger.info(
                f"Skipping cache hit from non-preferred source {cached_entry.source!r}"
            )
            cached_entry, cache_tier = None, "miss"
        if cached_entry:
            latency = (time.monotonic() - t0) * 1000
            OBSERVABILITY.observe("pipeline.query.latency_ms", latency, path="cache")
            OBSERVABILITY.incr("pipeline.query.state", state=DecisionState.VERIFIED.value, path="cache")
            logger.info(f"Serving from cache [{cache_tier}]  ({latency:.1f}ms)")
            # Reconstruct a synthetic decision result from the cache entry
            mock_draft = DraftAnswer(
                text                = cached_entry.verified_answer,
                token_probs         = [cached_entry.trust_score],
                sequence_confidence = cached_entry.trust_score,
                entropy_score       = 0.0,
            )
            mock_decision = DecisionResult(
                state              = DecisionState.VERIFIED,
                final_answer       = cached_entry.verified_answer,
                original_draft     = cached_entry.verified_answer,
                trust_score        = cached_entry.trust_score,
                ttl_recommendation = cached_entry.ttl,
                commit_type        = "full",
                evidence_used      = [
                    Evidence(
                        evidence_text=cached_entry.verified_answer,
                        raw_text=cached_entry.verified_answer,
                        source=cached_entry.source,
                        confidence=cached_entry.trust_score,
                        timestamp=time.time(),
                        agent_id="cache",
                    )
                ],
                reasoning          = "Served from VOLTA's verified cache.",
                recommendation     = "Safe to rely on this information.",
            )
            ui_out = self.ui.resolve(mock_decision)
            self._print_ui(ui_out)
            self._remember_result(
                profile.user_id,
                query_result,
                mock_draft,
                mock_decision,
                source=cached_entry.source,
            )
            return PipelineResult(
                query             = raw_query,
                query_result      = query_result,
                verification_mode = VerificationMode.SKIP,
                draft             = mock_draft,
                decision          = mock_decision,
                cache_tier        = cache_tier,
                served_from_cache = True,
                latency_ms        = latency,
            )

        tool_result = await self._maybe_run_tool_direct_path(
            raw_query, query_result, profile.user_id, t0, user_preferences
        )
        if tool_result is not None:
            return tool_result

        grounding_context = self._build_grounding_context(
            query_result, personal_context, user_preferences
        )

        # ── Verifiability gate ────────────────────────────────────────
        # Route before any agent work so we never spin up verification
        # for queries whose answer cannot be a verified fact.
        if query_result.verifiability == "speculative":
            return await self._run_speculative_path(
                raw_query, query_result, t0, profile.user_id, grounding_context
            )

        # ── Step 4+5: Draft Model + Post-Answer Gate ─────────────────
        if pre_mode == VerificationMode.VERIFY_FIRST:
            # P2 order: retrieve → draft → consensus → verification.
            logger.info("VERIFY_FIRST path: generating grounded draft before verification")
            draft = await self._generate_with_consensus(query_result, grounding_context)
            policy_decision = POLICY_ENGINE.refine(query_result, draft, policy_decision, cached_runtime_entry)
            final_mode = policy_decision.mode
            verify_result = await self.orchestrator.run(query_result, draft, final_mode)
            evidence_list = verify_result.evidence

        elif pre_mode == VerificationMode.SPECULATIVE:
            # Run draft and verification concurrently
            logger.info("SPECULATIVE path: concurrent generation + verification")
            draft_task   = asyncio.create_task(
                self._generate_with_consensus(query_result, grounding_context)
            )
            # We need a draft to pass to post_gate, but we can start
            # orchestration with an empty placeholder
            placeholder  = DraftAnswer("", [], 0.5, 0.0)
            verify_task  = asyncio.create_task(
                self.orchestrator.run(query_result, placeholder, pre_mode)
            )
            draft, verify_result = await asyncio.gather(draft_task, verify_task)
            evidence_list = verify_result.evidence

            # ── Step 5: Post-Answer Confidence Gate ──
            policy_decision = POLICY_ENGINE.refine(query_result, draft, policy_decision, cached_runtime_entry)
            final_mode = policy_decision.mode
            if self._consensus_requires_verification(query_result, draft):
                # Low self-consistency is a strong signal to force a full verification pass.
                final_mode = VerificationMode.VERIFY_FIRST
                logger.info(
                    f"Consensus forced VERIFY_FIRST (score={draft.consensus_score:.3f})"
                )
            if final_mode == VerificationMode.VERIFY_FIRST and not evidence_list:
                # Gate upgraded to verify-first but we already have concurrent results
                logger.info("Post-gate upgraded to VERIFY_FIRST; re-running agents")
                verify_result = await self.orchestrator.run(
                    query_result, draft, VerificationMode.VERIFY_FIRST
                )
                evidence_list = verify_result.evidence

        else:  # SKIP
            draft = await self._generate_with_consensus(query_result, grounding_context)
            policy_decision = POLICY_ENGINE.refine(query_result, draft, policy_decision, cached_runtime_entry)
            final_mode = policy_decision.mode
            if self._consensus_requires_verification(query_result, draft):
                final_mode = VerificationMode.VERIFY_FIRST
                logger.info(
                    f"Consensus forced VERIFY_FIRST (score={draft.consensus_score:.3f})"
                )
            if final_mode != VerificationMode.SKIP:
                logger.info(f"Post-gate overrode SKIP → {final_mode.value}")
                verify_result = await self.orchestrator.run(
                    query_result, draft, final_mode
                )
                evidence_list = verify_result.evidence
            else:
                verify_result = VerificationRunResult()
                evidence_list = []

        # ── Initial UI emit (CHECKING state) ─────────────────────────
        initial_ui = self.ui.initial_state(draft)
        logger.info(f"UI initial state: {initial_ui.badge}")

        # ── Step 6/7: Evidence Processing ─────────────────────────────
        # verification_ran = True whenever the orchestrator was invoked,
        # regardless of whether evidence survived the confidence filter.
        verification_ran = (final_mode != VerificationMode.SKIP)
        evidence_list    = self._apply_source_preferences(evidence_list, user_preferences)
        evidence_set     = self.ev_processor.process(evidence_list, query_result)

        # ── Step 7b: Auditor (Dad Layer — Clean Room) ──────────────────
        # Only run on non-trivial strategies — skip for llm_only / cache paths.
        # The auditor separates verified facts from disputed ones and adjusts
        # trust based on source authority + adversarial evidence weight.
        audit_report: Optional[AuditReport] = None
        if evidence_list and verification_ran:
            audit_report = AUDITOR.audit(
                evidence    = evidence_list,
                query_result = query_result,
                base_trust  = draft.sequence_confidence,
            )
            # Propagate conflict and warning from auditor into the decision
            if audit_report.has_conflict and not draft.warning_note:
                from dataclasses import replace as _replace
                draft = _replace(
                    draft,
                    warning_note = audit_report.audit_note or "Counter-evidence found.",
                )
            logger.debug(
                f"Auditor: trust={audit_report.adjusted_trust:.2f}  "
                f"warning={audit_report.warning_level}  "
                f"verified={len(audit_report.verified_facts)}  "
                f"disputed={len(audit_report.disputed_facts)}"
            )

        # ── Step 8: Decision Layer ─────────────────────────────────────
        decision = self.decision.decide(
            query_result, draft, evidence_set, verification_ran
        )
        self._annotate_verification_degradation(decision, verify_result)
        self._annotate_consensus_risk(decision, draft)

        # Analytical queries gather real evidence but their answer is
        # a reasoned conclusion, not a ground truth — cap the badge at
        # REASONING_SHOWN so callers always know inference was involved.
        if (
            query_result.verifiability == "analytical"
            and decision.state == DecisionState.VERIFIED
        ):
            decision = replace(decision, state=_REASONING_STATE)

        # ── Step 9: UI State Manager (final) ──────────────────────────
        ui_out = self.ui.resolve(decision)
        self._print_ui(ui_out)

        # ── Step 10: Cache Write ───────────────────────────────────────
        self.cache_writer.maybe_write(query_result, decision)
        self._learn_from_decision(decision)

        # ── Step 11: Feedback ──────────────────────────────────────────
        self.feedback.log(FeedbackRecord(
            query          = raw_query,
            canonical_query = query_result.canonical_query,
            user_id        = profile.user_id,
            draft_answer   = draft.text,
            verified_answer = decision.final_answer,
            was_corrected  = (decision.state == DecisionState.UPDATED),
            decision_state = decision.state.value,
            source         = decision.evidence_used[0].source if decision.evidence_used else "",
            agent_id       = decision.evidence_used[0].agent_id if decision.evidence_used else "",
        ))
        self._remember_result(profile.user_id, query_result, draft, decision)

        # ── Step 12: Store Decision (VOLTA cache vs personal store) ────
        self.store_decision.decide_and_write(
            profile.user_id, query_result, decision, QueryPath.VOLTA
        )

        latency = (time.monotonic() - t0) * 1000
        OBSERVABILITY.observe(  # End-to-end latency is the main user-facing SLI for the whole pipeline.
            "pipeline.query.latency_ms",
            latency,
            path=QueryPath.VOLTA.value,
        )
        OBSERVABILITY.incr(
            "pipeline.query.state",
            state=decision.state.value,
            path=QueryPath.VOLTA.value,
        )
        logger.info(f"Pipeline complete  ({latency:.1f}ms)  state={decision.state.value}")

        return PipelineResult(
            query             = raw_query,
            query_result      = query_result,
            verification_mode = final_mode,
            draft             = draft,
            decision          = decision,
            cache_tier        = "miss",
            served_from_cache = False,
            latency_ms        = latency,
            audit_report      = audit_report,
        )

    def metrics_snapshot(self) -> dict:
        # Expose a read-only snapshot so operators/tests can inspect runtime counters quickly.
        return OBSERVABILITY.snapshot()

    def render_dashboard(self) -> str:
        from analytics.dashboard import AnalyticsDashboard
        dashboard = AnalyticsDashboard()
        return dashboard.render(
            metrics=self.metrics_snapshot(),
            feedback_records=self.feedback.read_all(),
            drift_events=self.drift_events(),
            trust_snapshot=self.trust_snapshot(),
        )

    async def run_benchmark(self, cases=None, user_id: str = "benchmark-user"):
        from benchmark.runner import BenchmarkRunner
        runner = BenchmarkRunner(self)
        return await runner.run(cases=cases, user_id=user_id)

    async def run_adversarial_benchmark(self, user_id: str = "benchmark-user"):
        from benchmark.runner import ADVERSARIAL_BENCHMARK_CASES, BenchmarkRunner
        runner = BenchmarkRunner(self)
        return await runner.run(cases=ADVERSARIAL_BENCHMARK_CASES, user_id=user_id)

    async def _maybe_run_tool_direct_path(
        self,
        raw_query: str,
        query_result: QueryResult,
        user_id: Optional[str],
        t0: float,
        user_preferences: dict,
    ) -> Optional[PipelineResult]:
        allow_historical_sports_result = (
            query_result.fact_type == "sports_live"
            and query_result.relation_type == "winner"
            and query_result.verifiability == "historical"
        )
        if query_result.verifiability != "current_state" and not allow_historical_sports_result:
            return None  # Structured APIs should answer live facts, not speculative or analytical questions.
        if query_result.query_class != "factual_dynamic":
            return None
        if not self.agent_b.can_answer_directly(query_result):
            return None

        logger.info("TOOL_DIRECT path: trying structured API tools before LLM generation")
        evidence = await self.agent_b.query_direct_tools(raw_query, query_result)
        if not evidence:
            return None
        evidence = self._apply_source_preferences(evidence, user_preferences)
        if not evidence:
            return None

        if self._should_use_truth_engine_direct(query_result, evidence):
            decision = self._direct_truth_engine_decision(raw_query, query_result, evidence)
            if decision is not None:
                draft = DraftAnswer(
                    text=decision.final_answer,
                    token_probs=[decision.trust_score],
                    sequence_confidence=decision.trust_score,
                    entropy_score=0.0,
                    consensus_score=1.0,
                )

                ui_out = self.ui.resolve(decision)
                self._print_ui(ui_out)
                self.cache_writer.maybe_write(query_result, decision)
                self._learn_from_decision(decision)
                primary_source = decision.evidence_used[0].source if decision.evidence_used else ""
                primary_agent = decision.evidence_used[0].agent_id if decision.evidence_used else ""
                self.feedback.log(FeedbackRecord(
                    query=raw_query,
                    canonical_query=query_result.canonical_query,
                    user_id=user_id or "",
                    draft_answer=draft.text,
                    verified_answer=decision.final_answer,
                    was_corrected=False,
                    decision_state=decision.state.value,
                    source=primary_source,
                    agent_id=primary_agent,
                ))
                self._remember_result(user_id, query_result, draft, decision)
                self.store_decision.decide_and_write(
                    user_id, query_result, decision, QueryPath.VOLTA
                )

                latency = (time.monotonic() - t0) * 1000
                OBSERVABILITY.incr("pipeline.tool_direct.hit", fact_type=query_result.fact_type)
                OBSERVABILITY.incr("pipeline.tool_direct.truth_engine", fact_type=query_result.fact_type)
                OBSERVABILITY.observe("pipeline.query.latency_ms", latency, path="tool_direct")
                OBSERVABILITY.incr("pipeline.query.state", state=decision.state.value, path="tool_direct")
                return PipelineResult(
                    query=raw_query,
                    query_result=query_result,
                    verification_mode=VerificationMode.VERIFY_FIRST,
                    draft=draft,
                    decision=decision,
                    cache_tier="tool",
                    served_from_cache=False,
                    latency_ms=latency,
                )

        best = max(evidence, key=lambda item: item.confidence)
        if best.confidence < 0.70:
            return None
        if not self._allow_source(best.source, user_preferences):
            logger.info(f"Skipping tool-direct answer from non-preferred source {best.source!r}")
            return None

        is_authoritative_negative = best.evidence_text.startswith("[NO_RESULT]")
        final_text = re.sub(r"^\[NO_RESULT\]\s*", "", best.evidence_text).strip()
        if is_authoritative_negative:
            decision = DecisionResult(
                state=DecisionState.UNABLE_TO_VERIFY,
                final_answer=final_text,
                original_draft=final_text,
                trust_score=min(0.92, 0.50 + 0.40 * best.confidence),
                ttl_recommendation=0,
                commit_type="none",
                evidence_used=[best],
                warning_note="Structured provider returned no matching live/current result.",
            )
        else:
            decision = DecisionResult(
                state=DecisionState.VERIFIED,
                final_answer=best.evidence_text,
                original_draft=best.evidence_text,
                trust_score=min(0.98, 0.55 + 0.45 * best.confidence),
                ttl_recommendation=CONFIG.cache.fact_type_ttl.get(
                    query_result.fact_type,
                    CONFIG.cache.ttl_verified,
                ),
                commit_type="full",
                evidence_used=[best],
            )
        draft = DraftAnswer(
            text=decision.final_answer,
            token_probs=[decision.trust_score],
            sequence_confidence=decision.trust_score,
            entropy_score=0.0,
            consensus_score=1.0,
        )

        ui_out = self.ui.resolve(decision)
        self._print_ui(ui_out)
        self.cache_writer.maybe_write(query_result, decision)
        self._learn_from_decision(decision)
        self.feedback.log(FeedbackRecord(
            query=raw_query,
            canonical_query=query_result.canonical_query,
            user_id=user_id or "",
            draft_answer=draft.text,
            verified_answer=decision.final_answer,
            was_corrected=False,
            decision_state=decision.state.value,
            source=best.source,
            agent_id=best.agent_id,
        ))
        self._remember_result(user_id, query_result, draft, decision)
        self.store_decision.decide_and_write(
            user_id, query_result, decision, QueryPath.VOLTA
        )

        latency = (time.monotonic() - t0) * 1000
        OBSERVABILITY.incr("pipeline.tool_direct.hit", fact_type=query_result.fact_type)
        OBSERVABILITY.observe("pipeline.query.latency_ms", latency, path="tool_direct")
        OBSERVABILITY.incr("pipeline.query.state", state=decision.state.value, path="tool_direct")
        return PipelineResult(
            query=raw_query,
            query_result=query_result,
            verification_mode=VerificationMode.VERIFY_FIRST,
            draft=draft,
            decision=decision,
            cache_tier="tool",
            served_from_cache=False,
            latency_ms=latency,
        )

    def _should_use_truth_engine_direct(
        self,
        query_result: QueryResult,
        evidence: list[Evidence],
    ) -> bool:
        usable = [
            item for item in evidence
            if not item.evidence_text.startswith("[NO_RESULT]")
        ]
        if not usable:
            return False
        return (
            len(usable) > 1
            or query_result.risk_level == "high"
            or query_result.fact_type == "market"
        )

    def _direct_truth_engine_decision(
        self,
        raw_query: str,
        query_result: QueryResult,
        evidence: list[Evidence],
    ) -> Optional[DecisionResult]:
        usable = [
            item for item in evidence
            if not item.evidence_text.startswith("[NO_RESULT]")
        ]
        if not usable:
            return None

        payload = [
            {
                "source": item.source,
                "value": item.evidence_text,
                "timestamp": item.timestamp,
                "source_trust": item.confidence,
            }
            for item in usable
        ]
        truth = self.truth_engine.verify(raw_query, payload)
        state_name = truth.get("state", "LOW_CONFIDENCE")
        try:
            state = DecisionState[state_name]
        except KeyError:
            state = DecisionState.LOW_CONFIDENCE

        used_sources = set(truth.get("sources_used", []))
        used_evidence = [item for item in usable if item.source in used_sources]
        if not used_evidence and usable:
            used_evidence = [max(usable, key=lambda item: item.confidence)]

        if state == DecisionState.VERIFIED:
            ttl = CONFIG.cache.fact_type_ttl.get(
                query_result.fact_type,
                CONFIG.cache.ttl_verified,
            )
            commit_type = "full"
            warning_note = None
            conflict_reason = None
        elif state == DecisionState.CONFLICTING:
            ttl = CONFIG.cache.ttl_conflicting
            commit_type = "provisional"
            warning_note = truth.get("recommendation")
            conflict_reason = truth.get("reasoning")
        else:
            ttl = 0
            commit_type = "none"
            warning_note = f"{truth.get('reasoning', '')}. {truth.get('recommendation', '')}".strip(". ")
            conflict_reason = None

        logger.info(
            "TOOL_DIRECT truth-engine verdict: "
            f"state={state.value} confidence={truth.get('confidence', 0.0):.2f} "
            f"sources={truth.get('sources_used', [])} ignored={truth.get('ignored_sources', [])}"
        )

        return DecisionResult(
            state=state,
            final_answer=truth.get("answer", ""),
            original_draft=truth.get("answer", ""),
            trust_score=float(truth.get("confidence", 0.0)),
            ttl_recommendation=ttl,
            commit_type=commit_type,
            evidence_used=used_evidence,
            ignored_sources=list(truth.get("ignored_sources", [])),
            conflict_reason=conflict_reason,
            warning_note=warning_note,
            reasoning=truth.get("reasoning"),
            recommendation=truth.get("recommendation"),
        )

    async def _run_speculative_path(
        self,
        raw_query: str,
        query_result: QueryResult,
        t0: float,
        user_id: Optional[str],
        grounding_context: str,
    ) -> PipelineResult:
        """
        Handle queries where verifiability=speculative (future events, forecasts,
        probability questions).  No agents are invoked — there is no ground truth
        to verify against.  The model reasons over grounding context (cached facts,
        personal context) and the answer is always badged SPECULATIVE.
        """
        logger.info(
            f"SPECULATIVE path: "
            f"target={query_result.target_variable}  "
            f"scope={query_result.time_scope}/{query_result.time_horizon}  "
            f"modality={query_result.answer_modality}"
        )
        OBSERVABILITY.incr("pipeline.speculative.total")

        draft = await self._generate_with_consensus(query_result, grounding_context)

        decision = DecisionResult(
            state              = _SPECULATIVE_STATE,
            final_answer       = draft.text,
            original_draft     = draft.text,
            trust_score        = draft.sequence_confidence * 0.6,  # Discount: not verified.
            ttl_recommendation = 0,   # Speculative answers must not be cached as facts.
            commit_type        = "none",
            warning_note       = (
                "This is a forward-looking estimate based on model reasoning. "
                "It is not a verified fact and should not be relied on for decisions."
            ),
        )

        ui_out = self.ui.resolve(decision)
        self._print_ui(ui_out)

        # Feedback only — never write speculative answers to the fact cache.
        self.feedback.log(FeedbackRecord(
            query           = raw_query,
            canonical_query = query_result.canonical_query,
            user_id         = user_id or "",
            draft_answer    = draft.text,
            verified_answer = draft.text,
            was_corrected   = False,
            decision_state  = decision.state.value,
            source          = "",
            agent_id        = "",
        ))
        self._remember_result(user_id, query_result, draft, decision)

        latency = (time.monotonic() - t0) * 1000
        OBSERVABILITY.observe("pipeline.query.latency_ms", latency, path="speculative")
        OBSERVABILITY.incr("pipeline.query.state", state=decision.state.value, path="speculative")
        logger.info(f"Speculative path complete  ({latency:.1f}ms)")

        return PipelineResult(
            query             = raw_query,
            query_result      = query_result,
            verification_mode = VerificationMode.SKIP,
            draft             = draft,
            decision          = decision,
            cache_tier        = "none",
            served_from_cache = False,
            latency_ms        = latency,
        )

    def _build_grounding_context(
        self,
        query_result: QueryResult,
        personal_context: str,
        user_preferences: dict,
    ) -> str:
        snippets = []

        if personal_context:
            snippets.append(f"Personal context:\n{personal_context[:300]}")

        cached_entries = self.cache.grounding_context(
            query_result,
            limit=CONFIG.model.grounding_context_limit,
        )
        if user_preferences["preferred_sources"]:
            preferred = [
                entry for entry in cached_entries
                if self._source_matches_preferences(entry.source, user_preferences["preferred_sources"])
            ]
            # Strict users only ground on preferred sources when at least one is available.
            cached_entries = preferred or cached_entries
        for idx, entry in enumerate(cached_entries, start=1):
            snippets.append(
                f"Cached fact {idx}: {entry.verified_answer} "
                f"(source={entry.source}, trust={entry.trust_score:.2f})"
            )

        context = "\n".join(snippets).strip()
        if context:
            OBSERVABILITY.gauge("pipeline.grounding.snippets", len(snippets))
            logger.info(f"Grounding context prepared with {len(snippets)} snippet(s)")
        return context

    async def _generate_with_consensus(
        self,
        query_result: QueryResult,
        grounding_context: str,
    ) -> DraftAnswer:
        if not self._should_use_consensus(query_result):
            draft = await self.draft_model.generate(
                self._make_model_query(query_result, grounding_context)
            )
            draft.consensus_score = 1.0
            return draft

        style_hints = [
            "",
            "Be direct and concrete.",
            "Prefer one concise factual answer.",
        ][:max(1, CONFIG.model.consensus_candidate_count)]

        tasks = [
            asyncio.create_task(
                self.draft_model.generate(
                    self._make_model_query(query_result, grounding_context, style_hint)
                )
            )
            for style_hint in style_hints
        ]
        drafts = await asyncio.gather(*tasks)
        best_index, consensus_score = self._pick_consensus_draft(drafts)
        best = drafts[best_index]
        # Penalise unstable draft clusters so low-consensus answers are more likely to trigger verification.
        best.sequence_confidence *= 0.55 + 0.45 * consensus_score
        best.consensus_score = consensus_score

        OBSERVABILITY.observe("pipeline.consensus.score", consensus_score, query_class=query_result.query_class)
        logger.info(
            f"Consensus: picked draft {best_index + 1}/{len(drafts)} "
            f"score={consensus_score:.3f}"
        )
        return best

    def _make_model_query(
        self,
        query_result: QueryResult,
        grounding_context: str,
        style_hint: str = "",
    ) -> QueryResult:
        extras = []
        if grounding_context:
            extras.append(
                "Use this background only if it directly helps answer the question:\n"
                f"{grounding_context}"
            )
        if style_hint:
            extras.append(f"Answer style: {style_hint}")
        if not extras:
            return query_result

        augmented_query = f"{query_result.raw_query}\n\n" + "\n\n".join(extras)
        return replace(query_result, raw_query=augmented_query)

    def _pick_consensus_draft(self, drafts: list[DraftAnswer]) -> tuple[int, float]:
        if len(drafts) == 1:
            return 0, 1.0

        support_scores = []
        pairwise_scores = []
        for idx, draft in enumerate(drafts):
            others = [candidate for j, candidate in enumerate(drafts) if j != idx]
            similarities = [self._draft_similarity(draft.text, other.text) for other in others]
            support = sum(similarities) / len(similarities) if similarities else 1.0
            support_scores.append(support)
            pairwise_scores.extend(similarities)

        consensus_score = sum(pairwise_scores) / len(pairwise_scores) if pairwise_scores else 1.0
        best_index = max(
            range(len(drafts)),
            key=lambda idx: 0.60 * support_scores[idx] + 0.40 * drafts[idx].sequence_confidence,
        )
        return best_index, consensus_score

    def _draft_similarity(self, text_a: str, text_b: str) -> float:
        keyword_score = keyword_overlap_score(text_a, text_b)
        sequence_score = difflib.SequenceMatcher(
            None, text_a.lower(), text_b.lower()
        ).ratio()
        if embedding_backend() == "mock":
            return 0.55 * keyword_score + 0.45 * sequence_score
        semantic_score = semantic_similarity(text_a[:240], text_b[:240])
        return 0.45 * semantic_score + 0.25 * keyword_score + 0.30 * sequence_score

    def _should_use_consensus(self, query_result: QueryResult) -> bool:
        return query_result.query_class in {"factual_static", "factual_dynamic", "reasoning"}

    def _consensus_requires_verification(
        self,
        query_result: QueryResult,
        draft: DraftAnswer,
    ) -> bool:
        return (
            self._should_use_consensus(query_result)
            and draft.consensus_score < CONFIG.model.consensus_force_verify_threshold
        )

    def _request_budget_for(self, coins: int) -> tuple[int, str]:
        if coins >= CONFIG.reliability.verified_access_min_coins:
            # Verified members earn the largest burst budget because they already unlocked premium access.
            return CONFIG.reliability.verified_requests_per_window, "verified"
        if coins >= CONFIG.reliability.extended_access_min_coins:
            # Extended-access users get a wider window without fully removing the guardrail.
            return CONFIG.reliability.extended_requests_per_window, "extended"
        return CONFIG.reliability.default_requests_per_window, "default"

    def _annotate_verification_degradation(
        self,
        decision: DecisionResult,
        verify_result: VerificationRunResult,
    ) -> None:
        if not verify_result.degraded:
            return
        if decision.warning_note:
            return
        # Surface degraded verification only on cautious states so verified answers do not look noisy.
        if decision.state in (
            DecisionState.LOW_CONFIDENCE,
            DecisionState.UNABLE_TO_VERIFY,
            DecisionState.UNVERIFIED,
        ):
            decision.warning_note = verify_result.degraded_reason

    def _annotate_consensus_risk(
        self,
        decision: DecisionResult,
        draft: DraftAnswer,
    ) -> None:
        if draft.consensus_score >= CONFIG.model.consensus_force_verify_threshold:
            return
        if decision.warning_note:
            return
        if decision.state in (
            DecisionState.LOW_CONFIDENCE,
            DecisionState.UNABLE_TO_VERIFY,
            DecisionState.UNVERIFIED,
        ):
            decision.warning_note = (
                f"Low multi-answer consensus across draft candidates "
                f"({draft.consensus_score:.2f})"
            )

    # ------------------------------------------------------------------
    # Specialised path handlers
    # ------------------------------------------------------------------

    async def _run_coding_path(
        self, raw_query: str, query_result: QueryResult, t0: float,
        user_id: Optional[str] = None,
    ) -> PipelineResult:
        """
        CODING PATH:
        LLM generates answer → registered for community voting →
        shows COMMUNITY_PENDING until enough users confirm it works.
        """
        logger.info("  [CODING] Generating answer for community verification...")
        draft = await self.draft_model.generate(query_result)

        # Register with community layer
        record = self.community.register(raw_query, draft.text)
        badge  = self.community.badge_for(record)

        decision = DecisionResult(
            state             = DecisionState.COMMUNITY_PENDING,
            final_answer      = draft.text,
            original_draft    = draft.text,
            trust_score       = draft.sequence_confidence,
            ttl_recommendation = 0,   # no cache until COMMUNITY_VERIFIED
            commit_type       = "none",
        )

        logger.info(
            f"[CODING] {badge} | "
            f"answer={draft.text[:80]!r} | "
            f"vote via pipeline.vote(query, worked=True/False)"
        )

        latency = (time.monotonic() - t0) * 1000
        OBSERVABILITY.observe("pipeline.query.latency_ms", latency, path=QueryPath.CODING.value)
        OBSERVABILITY.incr(
            "pipeline.query.state",
            state=decision.state.value,
            path=QueryPath.CODING.value,
        )
        self.feedback.log(FeedbackRecord(
            query=raw_query, draft_answer=draft.text,
            canonical_query=query_result.canonical_query,
            user_id=user_id or "",
            verified_answer=draft.text, was_corrected=False,
            decision_state=DecisionState.COMMUNITY_PENDING.value,
        ))
        self._remember_result(user_id, query_result, draft, decision)

        # Store decision — coding answers go to personal store only until verified
        self.store_decision.decide_and_write(
            user_id, query_result, decision, QueryPath.CODING
        )

        return PipelineResult(
            query=raw_query, query_result=query_result,
            verification_mode=VerificationMode.SKIP,
            draft=draft, decision=decision,
            cache_tier="miss", served_from_cache=False,
            latency_ms=latency,
        )

    async def _run_personal_path(
        self, raw_query: str, query_result: QueryResult, t0: float,
        user_id: Optional[str] = None,
    ) -> PipelineResult:
        """
        PERSONAL PATH:
        LLM generates personalised advice → checked against Wikipedia
        guidelines → GUIDELINE_ALIGNED or UNABLE_TO_VERIFY.
        """
        logger.info("  [PERSONAL] Generating personalised advice...")
        draft = await self.draft_model.generate(query_result)

        # Use the shared self.agent_a instance — previously a new AgentA() was
        # constructed per call, wasting resources and bypassing any shared state.
        evidence = await self.agent_a.query(query_result.canonical_query, query_result)

        has_guideline = len(evidence) > 0 and evidence[0].confidence >= 0.50

        state = DecisionState.GUIDELINE_ALIGNED if has_guideline else DecisionState.UNABLE_TO_VERIFY
        badge = "✅ GUIDELINE ALIGNED" if has_guideline else "⚠️  UNABLE TO VERIFY"
        source = evidence[0].source if has_guideline else "No authoritative source found"

        decision = DecisionResult(
            state             = state,
            final_answer      = draft.text,
            original_draft    = draft.text,
            trust_score       = evidence[0].confidence if has_guideline else 0.30,
            ttl_recommendation = 3600,
            commit_type       = "provisional" if has_guideline else "none",
        )

        logger.info(
            f"[PERSONAL] {badge} | source={source[:60]!r} | "
            f"answer={draft.text[:80]!r} | "
            f"Note: personalised advice, not medical fact"
        )

        # Store decision — guideline-aligned goes to both caches; unverified to personal
        self.store_decision.decide_and_write(
            user_id, query_result, decision, QueryPath.PERSONAL
        )
        self.feedback.log(FeedbackRecord(
            query=raw_query,
            canonical_query=query_result.canonical_query,
            user_id=user_id or "",
            draft_answer=draft.text,
            verified_answer=decision.final_answer,
            was_corrected=False,
            decision_state=decision.state.value,
            source=evidence[0].source if evidence else "",
            agent_id=evidence[0].agent_id if evidence else "",
        ))
        self._remember_result(user_id, query_result, draft, decision)

        latency = (time.monotonic() - t0) * 1000
        OBSERVABILITY.observe("pipeline.query.latency_ms", latency, path=QueryPath.PERSONAL.value)
        OBSERVABILITY.incr(
            "pipeline.query.state",
            state=decision.state.value,
            path=QueryPath.PERSONAL.value,
        )
        return PipelineResult(
            query=raw_query, query_result=query_result,
            verification_mode=VerificationMode.SPECULATIVE,
            draft=draft, decision=decision,
            cache_tier="miss", served_from_cache=False,
            latency_ms=latency,
        )

    async def _run_creative_path(
        self, raw_query: str, query_result: QueryResult, t0: float,
        user_id: Optional[str] = None,
    ) -> PipelineResult:
        """
        CREATIVE PATH:
        LLM generates creative content → no verification → GENERATED badge.
        Community can rate it after.
        """
        logger.info("  [CREATIVE] Generating creative content...")
        draft = await self.draft_model.generate(query_result)

        decision = DecisionResult(
            state             = DecisionState.GENERATED,
            final_answer      = draft.text,
            original_draft    = draft.text,
            trust_score       = draft.sequence_confidence,
            ttl_recommendation = 0,
            commit_type       = "none",
        )

        logger.info(
            f"[CREATIVE] GENERATED | answer={draft.text[:80]!r} | "
            f"no verification — creative content has no ground truth"
        )

        # Store decision — creative goes to personal history only (no long-term memory)
        self.store_decision.decide_and_write(
            user_id, query_result, decision, QueryPath.CREATIVE
        )
        self.feedback.log(FeedbackRecord(
            query=raw_query,
            canonical_query=query_result.canonical_query,
            user_id=user_id or "",
            draft_answer=draft.text,
            verified_answer=decision.final_answer,
            was_corrected=False,
            decision_state=decision.state.value,
        ))
        self._remember_result(user_id, query_result, draft, decision)

        latency = (time.monotonic() - t0) * 1000
        OBSERVABILITY.observe("pipeline.query.latency_ms", latency, path=QueryPath.CREATIVE.value)
        OBSERVABILITY.incr(
            "pipeline.query.state",
            state=decision.state.value,
            path=QueryPath.CREATIVE.value,
        )
        return PipelineResult(
            query=raw_query, query_result=query_result,
            verification_mode=VerificationMode.SKIP,
            draft=draft, decision=decision,
            cache_tier="miss", served_from_cache=False,
            latency_ms=latency,
        )

    async def _run_conversational_path(
        self, raw_query: str, query_result: QueryResult, t0: float,
        user_id: Optional[str] = None,
    ) -> PipelineResult:
        """
        CONVERSATIONAL PATH:
        Direct LLM answer, no agents, no verification, instant.
        """
        logger.info("  [CONVERSATIONAL] Direct LLM answer...")
        draft = await self.draft_model.generate(query_result)

        decision = DecisionResult(
            state             = DecisionState.UNVERIFIED,
            final_answer      = draft.text,
            original_draft    = draft.text,
            trust_score       = draft.sequence_confidence,
            ttl_recommendation = 0,
            commit_type       = "none",
        )

        logger.info(f"[CONVERSATIONAL] answer={draft.text!r}")

        # Store decision — conversational goes to personal history, no long-term recall
        self.store_decision.decide_and_write(
            user_id, query_result, decision, QueryPath.CONVERSATIONAL
        )
        self.feedback.log(FeedbackRecord(
            query=raw_query,
            canonical_query=query_result.canonical_query,
            user_id=user_id or "",
            draft_answer=draft.text,
            verified_answer=decision.final_answer,
            was_corrected=False,
            decision_state=decision.state.value,
        ))
        self._remember_result(user_id, query_result, draft, decision)

        latency = (time.monotonic() - t0) * 1000
        OBSERVABILITY.observe("pipeline.query.latency_ms", latency, path=QueryPath.CONVERSATIONAL.value)
        OBSERVABILITY.incr(
            "pipeline.query.state",
            state=decision.state.value,
            path=QueryPath.CONVERSATIONAL.value,
        )
        return PipelineResult(
            query=raw_query, query_result=query_result,
            verification_mode=VerificationMode.SKIP,
            draft=draft, decision=decision,
            cache_tier="miss", served_from_cache=False,
            latency_ms=latency,
        )

    # ------------------------------------------------------------------
    # Community vote helper (call this from your app when user votes)
    # ------------------------------------------------------------------

    def vote(
        self,
        query: str,
        worked: bool,
        note: str = "",
        user_id: Optional[str] = None,
        is_first_vote: bool = False,
    ) -> str:
        """
        Record a community vote for a coding/personal answer.
        Awards coins to the voter if user_id is provided.
        Returns the updated badge string.

        Usage:
            pipeline.vote("how to reverse a string in python", worked=True, user_id="...")
        """
        record = self.community.get_record_by_query(query)
        if not record:
            return "No answer registered for this query yet."

        record, already_voted = self.community.vote(
            query, record.answer_text, worked, note,
            user_id=user_id or "",
        )
        badge = self.community.badge_for(record)

        if already_voted:
            logger.info(f"Vote rejected (duplicate) → {badge}")
            return f"You already voted on this answer. Current status: {badge}"

        logger.info(f"Vote recorded → {badge}")

        # Award coins to the voter (only for new votes, never duplicates)
        if user_id:
            self.identity.get_or_create(user_id)  # Ensure first-time voters have a persistent profile before rewards are applied.
            helped_verify = (
                record.worked_count + record.failed_count >= 5 and
                record.worked_count / max(record.worked_count + record.failed_count, 1) >= 0.8
            )
            coins_earned = self.coins.award_for_vote(
                user_id,
                note=note,
                is_first_vote=is_first_vote,
                helped_verify=helped_verify,
            )
            new_balance = self.coins.get_balance(user_id)
            new_badge   = self.coins.get_badge(user_id)
            logger.info(
                f"  Coins awarded: +{coins_earned} → total={new_balance} {new_badge}"
            )

        return badge

    def set_user_preferences(
        self,
        user_id: str,
        *,
        strict_mode: Optional[bool] = None,
        preferred_sources: Optional[list[str]] = None,
        response_style: Optional[str] = None,
    ) -> dict:
        if strict_mode is not None:
            self.personal.set_preference(self._explicit_pref(
                user_id, "strict_mode", "true" if strict_mode else "false"
            ))
        if preferred_sources is not None:
            clean_sources = [source.strip() for source in preferred_sources if source.strip()]
            self.personal.set_preference(self._explicit_pref(
                user_id, "preferred_sources", json.dumps(clean_sources)
            ))
        if response_style is not None:
            self.personal.set_preference(self._explicit_pref(
                user_id, "response_style", response_style.strip()
            ))
        return self.get_user_preferences(user_id)

    def get_user_preferences(self, user_id: Optional[str]) -> dict:
        if not user_id:
            return {"strict_mode": False, "preferred_sources": [], "response_style": ""}
        return {
            "strict_mode": self.personal.get_bool_preference(user_id, "strict_mode"),
            "preferred_sources": [
                value.lower() for value in self.personal.get_list_preference(user_id, "preferred_sources")
            ],
            "response_style": self.personal.get_preference(user_id, "response_style") or "",
        }

    def submit_feedback(
        self,
        query: str,
        correct: bool,
        note: str = "",
        user_id: Optional[str] = None,
    ) -> str:
        profile = self.identity.get_or_create(user_id)
        query_result = self.query_layer.process(query)
        latest = self._latest_result(profile.user_id, query_result.canonical_query)
        if latest is None:
            cached_entry = self.cache.peek_exact(query_result.canonical_query)
            if cached_entry:
                latest = {
                    "source": cached_entry.source,
                    "agent_id": self._infer_agent_id_from_source(cached_entry.source),
                    "final_answer": cached_entry.verified_answer,
                    "draft_answer": cached_entry.verified_answer,
                    "decision_state": "CACHED",
                }
        if latest is None:
            latest = self.feedback.find_latest(query_result.canonical_query, profile.user_id)
        if latest is None:
            latest = self.feedback.find_latest(query, profile.user_id)

        source = (latest or {}).get("source", "")
        agent_id = (latest or {}).get("agent_id", "")
        answer = (latest or {}).get("final_answer") or (latest or {}).get("verified_answer", "")
        draft_answer = (latest or {}).get("draft_answer", answer)
        decision_state = (latest or {}).get("decision_state") or (latest or {}).get("state", "")

        self.feedback.log(FeedbackRecord(
            query=query,
            canonical_query=query_result.canonical_query,
            user_id=profile.user_id,
            draft_answer=draft_answer,
            verified_answer=answer,
            was_corrected=False,
            decision_state=decision_state or "USER_FEEDBACK",
            source=source,
            agent_id=agent_id,
            user_feedback="correct" if correct else "wrong",
            feedback_note=note,
        ))

        weight = (
            CONFIG.learning.user_positive_weight
            if correct else
            CONFIG.learning.user_negative_weight
        )
        if source:
            self.trust.observe_source(source, correct=correct, weight=weight)
        if agent_id:
            self.trust.observe_agent(agent_id, correct=correct, weight=weight)

        OBSERVABILITY.incr("pipeline.feedback.total", label="correct" if correct else "wrong")
        if correct:
            return "Feedback recorded. Adaptive trust increased for this answer path."

        removed = self.cache.invalidate(query_result.canonical_query)  # Wrong feedback clears stale shared truth immediately.
        OBSERVABILITY.incr("pipeline.feedback.cache_invalidated")
        return (
            f"Feedback recorded. Adaptive trust lowered and {removed} cache slot(s) "
            f"were invalidated for re-verification."
        )

    def trust_snapshot(self) -> dict:
        return {
            "sources": self.trust.source_snapshot(),
            "agents": self.trust.agent_snapshot(),
        }

    def drift_events(self) -> list[dict]:
        return self.drift.read_all()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _print_ui(self, ui_out) -> None:
        print(ui_out.render())

    def _remember_result(
        self,
        user_id: Optional[str],
        query_result: QueryResult,
        draft: DraftAnswer,
        decision: DecisionResult,
        source: str = "",
        agent_id: str = "",
    ) -> None:
        key = ((user_id or "").strip(), query_result.canonical_query.strip().lower())
        payload = {
            "query": query_result.raw_query,
            "canonical_query": query_result.canonical_query,
            "draft_answer": draft.text,
            "final_answer": decision.final_answer,
            "decision_state": decision.state.value,
            "source": source or (decision.evidence_used[0].source if decision.evidence_used else ""),
            "agent_id": (
                agent_id
                or (decision.evidence_used[0].agent_id if decision.evidence_used else "")
                or self._infer_agent_id_from_source(source)
            ),
            "timestamp": time.time(),
        }
        with self._recent_results_lock:
            # Move existing key to end (most-recently-used) before updating.
            if key in self._recent_results:
                self._recent_results.move_to_end(key)
            self._recent_results[key] = payload
            # Evict the oldest entry when the ledger exceeds its size cap,
            # preventing unbounded memory growth in long-running deployments.
            while len(self._recent_results) > _RECENT_RESULTS_MAXSIZE:
                self._recent_results.popitem(last=False)

    def _latest_result(self, user_id: Optional[str], canonical_query: str) -> Optional[dict]:
        key = ((user_id or "").strip(), canonical_query.strip().lower())
        with self._recent_results_lock:
            return self._recent_results.get(key)

    def _allow_cached_entry(self, source: str, user_preferences: dict) -> bool:
        if not user_preferences["strict_mode"]:
            return True
        if not user_preferences["preferred_sources"]:
            return True
        return self._source_matches_preferences(source, user_preferences["preferred_sources"])

    def _allow_source(self, source: str, user_preferences: dict) -> bool:
        if not user_preferences["preferred_sources"]:
            return True
        if self._source_matches_preferences(source, user_preferences["preferred_sources"]):
            return True
        return not user_preferences["strict_mode"]

    def _apply_source_preferences(self, evidence_list, user_preferences: dict):
        preferred_sources = user_preferences["preferred_sources"]
        if not evidence_list or not preferred_sources:
            return evidence_list

        preferred = []
        adjusted = []
        for item in evidence_list:
            if self._source_matches_preferences(item.source, preferred_sources):
                boosted = replace(item, confidence=min(0.99, item.confidence + 0.08))
                preferred.append(boosted)  # Preferred sources get a small confidence lift before ranking.
                adjusted.append(boosted)
            else:
                adjusted.append(item)

        if user_preferences["strict_mode"] and preferred:
            return preferred  # Strict users only consider preferred-source evidence when available.
        return adjusted

    @staticmethod
    def _source_matches_preferences(source: str, preferred_sources: list[str]) -> bool:
        source_lower = (source or "").lower()
        return any(pref in source_lower for pref in preferred_sources)

    def _learn_from_decision(self, decision: DecisionResult) -> None:
        if decision.state not in {DecisionState.VERIFIED, DecisionState.UPDATED}:
            return
        for evidence in decision.evidence_used:
            # Verified outcomes provide a light automatic reward without waiting for explicit user feedback.
            self.trust.observe_source(
                evidence.source,
                correct=True,
                weight=CONFIG.learning.automatic_positive_weight,
            )
            if evidence.agent_id:
                self.trust.observe_agent(
                    evidence.agent_id,
                    correct=True,
                    weight=CONFIG.learning.automatic_positive_weight,
                )

    @staticmethod
    def _infer_agent_id_from_source(source: str) -> str:
        source_lower = (source or "").lower()
        if "wikipedia" in source_lower:
            return "A"
        if any(token in source_lower for token in ("alpha vantage", "cricapi", "gnews", "newsapi", "tavily", "brave", "duckduckgo")):
            return "B"
        if any(token in source_lower for token in ("reddit", "youtube", "hacker news", "twitter")):
            return "C"
        return ""

    @staticmethod
    def _explicit_pref(user_id: str, key: str, value: str):
        from user.personal_store import UserPreference
        return UserPreference(
            user_id=user_id,
            key=key,
            value=value,
            source="explicit",
            confidence=1.0,
        )
