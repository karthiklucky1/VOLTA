"""
Strategy Router
───────────────
Takes a fully-populated QueryResult (including the v2 QueryProfile fields:
domain, risk_level, user_goal) and returns a VerificationStrategy that every
downstream layer uses to decide:

  • how many sources to consult
  • whether to block on verification or run it in parallel
  • how strictly to apply the trust threshold
  • what kind of answer structure to produce

Strategies (in order of verification strictness):
  llm_only          — no external lookup; LLM answers directly (creative, personal chat)
  default           — standard single-pass verify (low-risk factual queries)
  aggregation       — gather multiple sources, rank + merge (exploratory / compare)
  multi_source      — require ≥2 independent sources before committing (decision queries)
  strict_verify     — maximum verification, hard failure on conflict (high-risk decisions)

The router is deterministic and stateless. No ML required — the signal is already
encoded in risk_level + user_goal + intent + verifiability from the understanding layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from utils.models import QueryResult
from utils.logging import get_logger

logger = get_logger("query.strategy")


# ---------------------------------------------------------------------------
# Strategy dataclass
# ---------------------------------------------------------------------------

@dataclass
class VerificationStrategy:
    """
    Output of the Strategy Router.  Consumed by the pipeline and agents.
    """
    name: str
    # How many independent sources are required before committing to an answer
    min_sources: int = 1
    # Trust threshold below which the answer is flagged UNABLE_TO_VERIFY
    trust_threshold: float = 0.50
    # If True, block response until verification completes (strict mode)
    # If False, run verification in parallel with LLM draft (fast mode)
    block_on_verify: bool = False
    # Max time (seconds) to wait for evidence before timing out
    evidence_timeout_s: float = 4.0
    # If True, expose conflict details in the response
    expose_conflicts: bool = True
    # Human-readable explanation of why this strategy was chosen
    reason: str = ""
    # Extra metadata for logging / debugging
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Named strategies (flyweights — created once, never mutated)
# ---------------------------------------------------------------------------

def _llm_only(reason: str = "") -> VerificationStrategy:
    return VerificationStrategy(
        name             = "llm_only",
        min_sources      = 0,
        trust_threshold  = 0.0,
        block_on_verify  = False,
        evidence_timeout_s = 0.0,
        expose_conflicts = False,
        reason           = reason or "No external verification needed",
    )

def _default(reason: str = "") -> VerificationStrategy:
    return VerificationStrategy(
        name             = "default",
        min_sources      = 1,
        trust_threshold  = 0.50,
        block_on_verify  = False,
        evidence_timeout_s = 4.0,
        expose_conflicts = True,
        reason           = reason or "Standard single-pass verification",
    )

def _aggregation(reason: str = "") -> VerificationStrategy:
    return VerificationStrategy(
        name             = "aggregation",
        min_sources      = 2,
        trust_threshold  = 0.55,
        block_on_verify  = False,
        evidence_timeout_s = 5.0,
        expose_conflicts = True,
        reason           = reason or "Multiple sources gathered and merged",
    )

def _multi_source(reason: str = "") -> VerificationStrategy:
    return VerificationStrategy(
        name             = "multi_source",
        min_sources      = 2,
        trust_threshold  = 0.65,
        block_on_verify  = True,
        evidence_timeout_s = 6.0,
        expose_conflicts = True,
        reason           = reason or "Decision query — requires ≥2 independent sources",
    )

def _strict_verify(reason: str = "") -> VerificationStrategy:
    return VerificationStrategy(
        name             = "strict_verify",
        min_sources      = 3,
        trust_threshold  = 0.75,
        block_on_verify  = True,
        evidence_timeout_s = 8.0,
        expose_conflicts = True,
        reason           = reason or "High-risk query — maximum verification applied",
    )


# ---------------------------------------------------------------------------
# Strategy Router
# ---------------------------------------------------------------------------

class StrategyRouter:
    """
    Stateless router: QueryResult → VerificationStrategy.

    Decision logic follows a clear priority order:
    1. Creative / personal generation  → llm_only          (no verification)
    2. High risk + decide              → strict_verify      (finance, health, legit)
    3. High risk (informational)       → multi_source       (verify before answering)
    4. Compare / exploratory intent    → aggregation        (gather + rank sources)
    5. Medium risk + decision          → multi_source
    6. All else                        → default
    """

    def route(self, profile: QueryResult) -> VerificationStrategy:
        intent       = profile.intent
        risk         = profile.risk_level
        goal         = profile.user_goal
        domain       = profile.domain
        verifiability = profile.verifiability
        modality     = profile.answer_modality

        # ── 1. No-verify path ───────────────────────────────────────────────
        if intent == "creative" or goal == "create":
            strategy = _llm_only("Creative/generative query — LLM handles directly")
            self._log(profile, strategy)
            return strategy

        if verifiability == "speculative":
            # Future predictions — LLM can speculate, no external source can verify
            strategy = _llm_only("Speculative/future query — no external source available")
            self._log(profile, strategy)
            return strategy

        # ── 2. Strict verify: high-risk + action intent ─────────────────────
        if risk == "high" and goal == "decide":
            strategy = _strict_verify(
                f"High-risk {domain} decision — user is about to act on this answer"
            )
            self._log(profile, strategy)
            return strategy

        # ── 3. Multi-source: high-risk but informational ────────────────────
        if risk == "high":
            strategy = _multi_source(
                f"High-risk {domain} query — requires ≥2 sources before committing"
            )
            self._log(profile, strategy)
            return strategy

        # ── 4. Aggregation: compare or exploratory queries ──────────────────
        if goal == "compare" or modality == "explanation":
            strategy = _aggregation(
                f"Compare/exploratory query in {domain} — gathering multiple perspectives"
            )
            self._log(profile, strategy)
            return strategy

        # ── 5. Multi-source: medium risk + decision ──────────────────────────
        if risk == "medium" and goal == "decide":
            strategy = _multi_source(
                f"Medium-risk {domain} decision — user needs reliable answer"
            )
            self._log(profile, strategy)
            return strategy

        # ── 6. Debug queries: skip verification, route to code agent ─────────
        if goal == "debug":
            strategy = _llm_only("Debug/code fix query — no factual verification needed")
            self._log(profile, strategy)
            return strategy

        # ── 7. Default: standard single-pass verification ───────────────────
        strategy = _default(f"Standard {domain} query — single-pass verification")
        self._log(profile, strategy)
        return strategy

    @staticmethod
    def _log(profile: QueryResult, strategy: VerificationStrategy) -> None:
        logger.debug(
            f"Strategy → {strategy.name:14}  "
            f"risk={profile.risk_level:6}  goal={profile.user_goal:7}  "
            f"domain={profile.domain:8}  "
            f"min_src={strategy.min_sources}  "
            f"threshold={strategy.trust_threshold:.2f}  "
            f"block={strategy.block_on_verify}  "
            f"reason='{strategy.reason}'"
        )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

STRATEGY_ROUTER = StrategyRouter()
