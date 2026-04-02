"""
Pre-decision validator
──────────────────────
Runs after evidence scoring and before final decision promotion.

Its job is simple:
- compact obviously noisy price snippets into a short quote
- reject evidence that does not structurally match the queried relation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

from evidence.processor import ProcessedEvidence, ProcessedEvidenceSet
from utils.models import QueryResult


@dataclass
class ValidationFailure:
    source: str
    reason: str


@dataclass
class ValidationResult:
    evidence_set: ProcessedEvidenceSet
    rejected: List[ValidationFailure] = field(default_factory=list)


class PreDecisionValidator:
    def __init__(
        self,
        *,
        price_compactor: Callable[[QueryResult, str, str], str],
        price_check: Callable[[QueryResult, str], bool],
        economic_check: Callable[[QueryResult, str], bool],
        scientific_check: Callable[[QueryResult, str], bool],
        current_role_check: Callable[[QueryResult, str], bool],
    ) -> None:
        self._price_compactor = price_compactor
        self._price_check = price_check
        self._economic_check = economic_check
        self._scientific_check = scientific_check
        self._current_role_check = current_role_check

    def validate(
        self,
        query_result: QueryResult,
        evidence_set: ProcessedEvidenceSet,
    ) -> ValidationResult:
        kept: List[ProcessedEvidence] = []
        rejected: List[ValidationFailure] = []

        for item in evidence_set.items:
            original_text = item.original.evidence_text or ""
            raw_text = item.original.raw_text or original_text

            compacted = self._price_compactor(query_result, original_text, raw_text)
            if compacted:
                item.original.evidence_text = compacted
            text = item.original.evidence_text or original_text

            reason = self._reject_reason(query_result, text)
            if reason:
                rejected.append(ValidationFailure(source=item.original.source, reason=reason))
                continue
            kept.append(item)

        contradiction_summary = None
        contradicted = [item for item in kept if item.is_contradicted]
        if contradicted:
            reasons = [item.contradiction_reason for item in contradicted if item.contradiction_reason]
            contradiction_summary = "; ".join(sorted(set(reasons))) if reasons else evidence_set.contradiction_summary

        return ValidationResult(
            evidence_set=ProcessedEvidenceSet(
                items=kept,
                has_contradictions=bool(contradicted),
                contradiction_summary=contradiction_summary,
            ),
            rejected=rejected,
        )

    def _reject_reason(self, query_result: QueryResult, text: str) -> Optional[str]:
        relation = (query_result.relation_type or "").lower()

        if relation == "price_quote" and not self._price_check(query_result, text):
            return "price_quote_structure"
        if relation == "economic_indicator" and not self._economic_check(query_result, text):
            return "economic_indicator_structure"
        if relation in {
            "sci_formula",
            "sci_boiling_point",
            "sci_melting_point",
            "sci_atomic_property",
            "sci_physical_constant",
        } and not self._scientific_check(query_result, text):
            return "scientific_structure"
        if relation in {
            "org_leader",
            "org_finance_leader",
            "head_of_state",
            "chief_minister",
        } and not self._current_role_check(query_result, text):
            return "current_role_structure"
        return None
