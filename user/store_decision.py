"""
VOLTA Store Decision Layer
───────────────────────────
After every pipeline response, decides where the result goes:

  VOLTA universal cache  → facts that are true for everyone
  Personal store         → answers with personal context baked in
  Both                   → guideline-aligned advice (generic part to cache,
                           personalised part to personal store)
  Neither                → creative content, low-confidence answers

Rules:
  VERIFIED / UPDATED factual answers   → VOLTA cache only
  COMMUNITY_VERIFIED coding answers    → VOLTA cache only (shared truth)
  GUIDELINE_ALIGNED personal advice    → both (generic facts to cache, context to personal)
  COMMUNITY_PENDING coding answers     → personal store only (not yet verified)
  GENERATED creative                   → personal store only (no universal truth)
  CONFLICTING / LOW_CONFIDENCE /
  UNABLE_TO_VERIFY                     → personal store only (not reliable enough for cache)
  CONVERSATIONAL / quick chat          → personal store only (no factual value)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from utils.models import DecisionResult, DecisionState, QueryResult, QueryPath
from user.personal_store import PersonalStore, ConversationEntry
from utils.logging import get_logger

logger = get_logger("user.store_decision")


@dataclass
class StoreDecision:
    write_to_volta_cache: bool
    write_to_personal_store: bool
    should_remember: bool        # tag for personal store entry
    reason: str


class StoreDecisionLayer:
    """
    Decides where to write each response after pipeline completion.
    Called at the end of every pipeline run.
    """

    def __init__(self, personal_store: PersonalStore) -> None:
        self._store = personal_store

    def decide_and_write(
        self,
        user_id: Optional[str],
        query_result: QueryResult,
        decision: DecisionResult,
        query_path: QueryPath,
    ) -> StoreDecision:
        """
        Make the store decision and write to personal store if needed.
        VOLTA cache writing is handled separately by CacheWriteLayer.
        """
        sd = self._decide(decision.state, query_path, query_result)

        if user_id and sd.write_to_personal_store:
            entry = ConversationEntry(
                user_id        = user_id,
                query          = query_result.raw_query,
                answer         = decision.final_answer,
                fact_type      = query_result.fact_type,
                query_path     = query_path.value,
                decision_state = decision.state.value,
                should_remember = sd.should_remember,
            )
            self._store.save_conversation(entry)
            logger.debug(
                f"  Personal store write: {user_id[:8]}... "
                f"[{query_path.value}/{decision.state.value}]"
            )

        logger.debug(
            f"  StoreDecision: volta_cache={sd.write_to_volta_cache} "
            f"personal={sd.write_to_personal_store} — {sd.reason}"
        )
        return sd

    # ------------------------------------------------------------------
    # Decision rules
    # ------------------------------------------------------------------

    def _decide(
        self,
        state: DecisionState,
        path: QueryPath,
        query_result: QueryResult,
    ) -> StoreDecision:

        # ── VERIFIED / UPDATED factual answers ───────────────────────
        # Universal truth — goes to VOLTA cache, also save to personal for history
        if state in (DecisionState.VERIFIED, DecisionState.UPDATED):
            return StoreDecision(
                write_to_volta_cache    = True,
                write_to_personal_store = True,
                should_remember         = True,
                reason = "Verified factual answer → VOLTA cache + personal history"
            )

        # ── COMMUNITY_VERIFIED coding answers ─────────────────────────
        # Verified by community → universal truth, good for cache
        if state == DecisionState.COMMUNITY_VERIFIED:
            return StoreDecision(
                write_to_volta_cache    = True,
                write_to_personal_store = True,
                should_remember         = True,
                reason = "Community verified → VOLTA cache + personal history"
            )

        # ── COMMUNITY_PENDING ─────────────────────────────────────────
        # Not verified yet → personal store only
        if state == DecisionState.COMMUNITY_PENDING:
            return StoreDecision(
                write_to_volta_cache    = False,
                write_to_personal_store = True,
                should_remember         = True,
                reason = "Community pending → personal store only (not yet verified)"
            )

        # ── GUIDELINE_ALIGNED personal advice ─────────────────────────
        # Factual guideline part is universal, personal part is private
        if state == DecisionState.GUIDELINE_ALIGNED:
            return StoreDecision(
                write_to_volta_cache    = True,   # generic guideline facts
                write_to_personal_store = True,   # personalised answer
                should_remember         = True,
                reason = "Guideline aligned → both caches (generic to VOLTA, personal to user)"
            )

        # ── GENERATED creative content ────────────────────────────────
        # No universal truth — personal store for history only
        if state == DecisionState.GENERATED:
            return StoreDecision(
                write_to_volta_cache    = False,
                write_to_personal_store = True,
                should_remember         = False,   # creative output, low recall value
                reason = "Creative content → personal history only (low recall value)"
            )

        # ── CONFLICTING / LOW_CONFIDENCE / UNABLE_TO_VERIFY ───────────
        # Keep a short per-user history, but do not promote these answers into memory.
        if state in (
            DecisionState.CONFLICTING,
            DecisionState.LOW_CONFIDENCE,
            DecisionState.UNABLE_TO_VERIFY,
        ):
            return StoreDecision(
                write_to_volta_cache    = False,
                write_to_personal_store = True,
                should_remember         = False,
                reason = f"{state.value} → personal store only (not reliable for cache)"
            )

        # ── UNVERIFIED / CONVERSATIONAL ───────────────────────────────
        if path == QueryPath.CONVERSATIONAL:
            return StoreDecision(
                write_to_volta_cache    = False,
                write_to_personal_store = True,
                should_remember         = False,   # casual chat, no long-term value
                reason = "Conversational → personal history, not remembered long-term"
            )

        # ── Default fallback ──────────────────────────────────────────
        return StoreDecision(
            write_to_volta_cache    = False,
            write_to_personal_store = True,
            should_remember         = True,
            reason = "Default → personal store only"
        )
