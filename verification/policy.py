"""
Unified verification policy engine
──────────────────────────────────
Owns the decision of whether VOLTA should verify, how aggressively it should
publish drafts, and which verification agents should be used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from cache.freshness import CACHE_FRESHNESS
from config import CONFIG
from utils.models import CacheEntry, DraftAnswer, FreshnessClass, QueryResult, VerificationMode


class PublishPolicy(str, Enum):
    SHOW_DRAFT = "show_draft"
    HOLD_UNTIL_VERIFIED = "hold_until_verified"


@dataclass
class VerificationPolicyDecision:
    mode: VerificationMode
    publish_policy: PublishPolicy
    reasons: List[str] = field(default_factory=list)
    calibrated_confidence: float = 0.0
    cache_freshness: Optional[FreshnessClass] = None


class VerificationPolicyEngine:
    _HIGH_CHURN_FACT_TYPES = {"market", "political", "news_live", "sports_live"}

    def pre_decide(
        self,
        query_result: QueryResult,
        cache_entry: Optional[CacheEntry] = None,
    ) -> VerificationPolicyDecision:
        reasons: List[str] = []
        cache_freshness: Optional[FreshnessClass] = None

        if cache_entry is not None:
            cache_freshness = CACHE_FRESHNESS.classify_query_entry(query_result, cache_entry)
            reasons.append(f"cache={cache_freshness.value}")

        if query_result.query_class in {"creative", "code", "personal"}:
            return VerificationPolicyDecision(
                mode=VerificationMode.SKIP,
                publish_policy=PublishPolicy.SHOW_DRAFT,
                reasons=["specialized_path"],
                cache_freshness=cache_freshness,
            )

        if query_result.verifiability == "speculative":
            return VerificationPolicyDecision(
                mode=VerificationMode.SPECULATIVE,
                publish_policy=PublishPolicy.SHOW_DRAFT,
                reasons=["speculative_query"],
                cache_freshness=cache_freshness,
            )

        if query_result.query_class in {"opinion", "reasoning"} or query_result.verifiability == "analytical":
            reasons.append("parallel_verification")
            return VerificationPolicyDecision(
                mode=VerificationMode.SPECULATIVE,
                publish_policy=PublishPolicy.SHOW_DRAFT,
                reasons=reasons,
                cache_freshness=cache_freshness,
            )

        hold_draft = self._should_hold_draft(query_result)

        if self._requires_verify_first(query_result, cache_freshness):
            reasons.append("verify_first_policy")
            return VerificationPolicyDecision(
                mode=VerificationMode.VERIFY_FIRST,
                publish_policy=PublishPolicy.HOLD_UNTIL_VERIFIED if hold_draft else PublishPolicy.SHOW_DRAFT,
                reasons=reasons,
                cache_freshness=cache_freshness,
            )

        if cache_freshness == FreshnessClass.SOFT_STALE:
            reasons.append("soft_stale_cache")
            return VerificationPolicyDecision(
                mode=VerificationMode.SPECULATIVE,
                publish_policy=PublishPolicy.SHOW_DRAFT,
                reasons=reasons,
                cache_freshness=cache_freshness,
            )

        reasons.append("low_risk_skip")
        return VerificationPolicyDecision(
            mode=VerificationMode.SKIP,
            publish_policy=PublishPolicy.SHOW_DRAFT,
            reasons=reasons,
            cache_freshness=cache_freshness,
        )

    def refine(
        self,
        query_result: QueryResult,
        draft: DraftAnswer,
        initial: VerificationPolicyDecision,
        cache_entry: Optional[CacheEntry] = None,
    ) -> VerificationPolicyDecision:
        calibrated = self.calibrated_confidence(draft)
        reasons = list(initial.reasons)
        cache_freshness = initial.cache_freshness
        if cache_freshness is None and cache_entry is not None:
            cache_freshness = CACHE_FRESHNESS.classify_query_entry(query_result, cache_entry)

        mode = initial.mode
        publish_policy = initial.publish_policy

        if cache_freshness in {FreshnessClass.SOFT_STALE, FreshnessClass.HARD_STALE}:
            reasons.append(f"cache_refresh={cache_freshness.value}")
            if mode == VerificationMode.SKIP:
                mode = VerificationMode.SPECULATIVE

        if calibrated < CONFIG.verification.hold_draft_confidence_threshold and self._should_hold_draft(query_result):
            mode = VerificationMode.VERIFY_FIRST
            publish_policy = PublishPolicy.HOLD_UNTIL_VERIFIED
            reasons.append("low_conf_hold")
        elif calibrated < CONFIG.verification.verify_confidence_threshold and mode == VerificationMode.SKIP:
            mode = VerificationMode.SPECULATIVE
            reasons.append("low_conf_verify")

        return VerificationPolicyDecision(
            mode=mode,
            publish_policy=publish_policy,
            reasons=reasons,
            calibrated_confidence=calibrated,
            cache_freshness=cache_freshness,
        )

    def select_agent_path(self, query_result: QueryResult) -> List[str]:
        if query_result.query_class == "opinion" or query_result.fact_type == "opinion":
            return ["B", "C"]
        if query_result.verifiability == "analytical" or query_result.query_class == "reasoning":
            return ["A", "B"]
        if self._is_current_state(query_result):
            path = ["B", "A"]
            if query_result.risk_level == "high":
                path.append("C")
            return path[: CONFIG.verification.max_agent_hops]
        if query_result.verifiability in {"ground_truth", "historical"}:
            return ["A", "B"]
        return ["A"]

    @staticmethod
    def calibrated_confidence(draft: DraftAnswer) -> float:
        entropy_penalty = min(draft.entropy_score / 5.0, 1.0)
        return draft.sequence_confidence * (1.0 - entropy_penalty * 0.5)

    def _should_hold_draft(self, query_result: QueryResult) -> bool:
        return (
            self._is_current_state(query_result)
            or query_result.risk_level == "high"
            or query_result.user_goal == "decide"
            or query_result.fact_type in self._HIGH_CHURN_FACT_TYPES
        )

    def _requires_verify_first(
        self,
        query_result: QueryResult,
        cache_freshness: Optional[FreshnessClass],
    ) -> bool:
        if cache_freshness == FreshnessClass.HARD_STALE:
            return True
        if self._is_current_state(query_result):
            return True
        if query_result.fact_type in CONFIG.verification.verify_first_fact_types:
            return True
        if query_result.risk_level == "high" and bool(query_result.entities or query_result.linked_entities):
            return True
        if query_result.verifiability in {"ground_truth", "historical"} and query_result.query_class == "factual_static":
            return True
        return False

    @staticmethod
    def _is_current_state(query_result: QueryResult) -> bool:
        return (
            query_result.verifiability == "current_state"
            or query_result.time_sensitive == "current"
            or query_result.fact_type in {"market", "political", "news_live", "sports_live"}
        )


POLICY_ENGINE = VerificationPolicyEngine()
