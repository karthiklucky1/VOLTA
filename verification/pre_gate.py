"""
Pre-Answer Verification Gate
─────────────────────────────
Decides the verification strategy BEFORE generation starts.

Decision logic (evaluated top-to-bottom — first match wins):

1. VERIFY_FIRST   — if fact_type is in the critical set, or time_sensitive=current
                    AND entities present. Block answer until verified.
2. SKIP           — if fact_type is historical or creative intent (fast path).
3. SPECULATIVE    — default for factual + unknown time + entities present.
4. SKIP           — catch-all (no entities, low-risk intent).
"""

from __future__ import annotations

from config import CONFIG
from utils.models import QueryResult, VerificationMode
from utils.logging import get_logger
from verification.policy import POLICY_ENGINE

logger = get_logger("verification.pre_gate")


class PreAnswerVerificationGate:

    def decide(self, query_result: QueryResult) -> VerificationMode:
        decision = POLICY_ENGINE.pre_decide(query_result)
        reason = ", ".join(decision.reasons) or "policy_default"
        logger.info(f"Pre-gate decision: {decision.mode.value}  ({reason})")
        return decision.mode
