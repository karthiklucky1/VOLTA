"""
Post-Answer Confidence Gate
────────────────────────────
After the draft model has generated an answer, re-evaluate whether
verification is still needed — even if the pre-gate said SKIP.

This implements the ATS (Adaptive Thresholding System) concept:
  • Calibrated confidence   = sequence_confidence × (1 - entropy_normalised)
  • Override to SPECULATIVE if calibrated confidence < threshold
  • Override to VERIFY_FIRST if confidence is critically low
"""

from __future__ import annotations

from config import CONFIG
from utils.models import DraftAnswer, QueryResult, VerificationMode
from utils.logging import get_logger
from verification.policy import POLICY_ENGINE, PublishPolicy, VerificationPolicyDecision

logger = get_logger("verification.post_gate")

# Entropy normalisation constant — maps typical entropy range [0, 5] to [0, 1]
_ENTROPY_NORM_FACTOR = 5.0


class PostAnswerConfidenceGate:

    def refine(
        self,
        pre_mode: VerificationMode,
        draft: DraftAnswer,
        query_result: QueryResult,
    ) -> VerificationMode:
        """
        Returns the final VerificationMode to use.
        May upgrade a SKIP to SPECULATIVE or VERIFY_FIRST.
        Never downgrades VERIFY_FIRST.
        """
        initial = VerificationPolicyDecision(
            mode=pre_mode,
            publish_policy=PublishPolicy.SHOW_DRAFT,
        )
        refined = POLICY_ENGINE.refine(query_result, draft, initial)
        logger.debug(
            f"Post-gate: raw_conf={draft.sequence_confidence:.3f}  "
            f"entropy={draft.entropy_score:.3f}  "
            f"calibrated={refined.calibrated_confidence:.3f}"
        )
        if refined.mode != pre_mode:
            logger.info(
                f"Post-gate OVERRIDE: {pre_mode.value} → {refined.mode.value}  "
                f"({'/'.join(refined.reasons[-2:]) or 'policy'})"
            )
        else:
            logger.debug(f"Post-gate: no override, keeping {pre_mode.value}")
        return refined.mode
