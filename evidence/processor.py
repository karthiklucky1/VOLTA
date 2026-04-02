"""
Evidence Processing Layer
──────────────────────────
Transforms raw evidence from agents into a validated, enriched, and
de-duplicated set of claims ready for the Decision Layer.

Pipeline (per evidence item)
  1. Entity validation    — does the evidence actually mention query entities?
  2. Claim extraction     — extract (subject, relation, value) triples
  3. Freshness scoring    — penalise stale timestamps
  4. Contradiction detection — flag items that conflict with each other

Output: a ProcessedEvidenceSet passed directly to the Decision Layer.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config import CONFIG
from utils.models import Claim, Evidence, QueryResult
from utils.logging import get_logger
from utils.helpers import support_signal_breakdown

logger = get_logger("evidence.processor")


# ---------------------------------------------------------------------------
# Simple claim extraction patterns
# ---------------------------------------------------------------------------

_CLAIM_PATTERNS: List[Tuple[str, str, str]] = [
    # pattern, relation, extraction group hint
    # The org-name capture uses a non-greedy group + lookahead so trailing
    # attribution phrases ("says Reddit", "according to …", "since 2020") do
    # not get swallowed into the org-name value — which would break
    # contradiction key matching across agents.
    (r"(\w[\w\s]+?) is (the )?(?:ceo|chief executive)(?: of)? "
     r"([\w][\w\s]{0,50}?)(?=[.,;!?]|\s+(?:says|according|claims|per|notes|"
     r"reports|and|but|or|since|because|who|which|that|from|with)\b|\s*$)",
     "is_ceo_of",        "person → org"),
    (r"(\w[\w\s]+?) (?:won|defeated) ([\w\s]+?) (?:in|at) ([\w\s]+)",
     "won_against",      "winner → opponent"),
    (r"capital of ([\w\s]+?) is ([\w\s]+)",
     "capital_of",       "country → city"),
    (r"([\w\s]+?) (?:was|is) born (?:in|on) ([\w\d\s,]+)",
     "born_in",          "person → date/place"),
    (r"(\w[\w\s]+?) (?:is|are|was|were) (?:the )?([\w\s]+)",
     "is_a",             "entity → description"),
]


# ---------------------------------------------------------------------------
# Freshness scoring
# ---------------------------------------------------------------------------

_FRESHNESS_BRACKETS: List[Tuple[float, float]] = [
    # (max_age_seconds, score)
    (3_600,     1.00),   # < 1 h  → perfect freshness
    (21_600,    0.95),   # < 6 h
    (86_400,    0.85),   # < 1 day
    (259_200,   0.65),   # < 3 days
    (604_800,   0.50),   # < 1 week
    (2_592_000, 0.35),   # < 30 days
    (31_536_000,0.20),   # < 1 year
]


def _freshness_score(timestamp: float) -> float:
    age = time.time() - timestamp
    for max_age, score in _FRESHNESS_BRACKETS:
        if age < max_age:
            return score
    return 0.10   # > 1 year old


# ---------------------------------------------------------------------------
# Output data structure
# ---------------------------------------------------------------------------

@dataclass
class ProcessedEvidence:
    original: Evidence
    claims: List[Claim]
    freshness_score: float
    entity_match_score: float   # 0-1 — how well it matches query entities
    support_score: float = 0.0  # 0-1 — does the evidence actually answer the normalized relation?
    is_contradicted: bool = False
    contradiction_reason: Optional[str] = None

    @property
    def composite_score(self) -> float:
        """
        Weighted composite score for evidence ranking.

        Weight rationale (adjusted from original 0.30/0.20/0.15/0.35):
          support_score    0.45  — directly measures "does evidence answer the query"
                                   (was 0.35; raised because static agent confidence
                                   doesn't reflect actual data quality per request)
          confidence       0.25  — agent confidence is static (A=0.90, B=0.65, C=0.45)
                                   and can't distinguish good from bad within an agent
                                   (was 0.30; reduced to avoid over-weighting Wikipedia)
          freshness_score  0.20  — unchanged; time-decay is meaningful for live queries
          entity_match     0.10  — reduced from 0.15; entity presence alone is a weak
                                   signal — a Wikipedia intro mentions entities without
                                   answering the specific relation asked
        """
        return (
            0.25 * self.original.confidence
            + 0.20 * self.freshness_score
            + 0.10 * self.entity_match_score
            + 0.45 * self.support_score
        )


@dataclass
class ProcessedEvidenceSet:
    items: List[ProcessedEvidence] = field(default_factory=list)
    has_contradictions: bool = False
    contradiction_summary: Optional[str] = None

    @property
    def best(self) -> Optional[ProcessedEvidence]:
        # Final answer selection must ignore contradicted evidence whenever possible.
        if self.non_contradicted:
            return max(self.non_contradicted, key=lambda x: x.composite_score)
        if not self.items:
            return None
        return None

    @property
    def strongest_contradicted(self) -> Optional[ProcessedEvidence]:
        # Keep the top conflicted item around so the UI/decision layer can explain the clash.
        contradicted = [i for i in self.items if i.is_contradicted]
        if not contradicted:
            return None
        return max(contradicted, key=lambda x: x.composite_score)

    @property
    def non_contradicted(self) -> List[ProcessedEvidence]:
        return [i for i in self.items if not i.is_contradicted]

    @property
    def contradicted(self) -> List[ProcessedEvidence]:
        return [i for i in self.items if i.is_contradicted]

    def top_contradictions(self, limit: int = 2) -> List[ProcessedEvidence]:
        ranked = sorted(
            self.contradicted,
            key=lambda item: item.composite_score,
            reverse=True,
        )
        return ranked[: max(0, limit)]


# ---------------------------------------------------------------------------
# Domain-Relation Compatibility Gate
# ---------------------------------------------------------------------------
# Social media and user-generated content platforms are high-signal for
# opinions (Agent C), but carry near-zero informational value for factual
# queries (demographics, geography, science, economics).
# Hard-blocking them for authoritative relation types prevents garbage like
# "population of Tokyo is approximately 10" sourced from facebook.com.

_SOCIAL_MEDIA_DOMAINS = frozenset({
    "facebook.com", "instagram.com", "x.com", "twitter.com",
    "tiktok.com", "snapchat.com", "pinterest.com",
    "threads.net", "tumblr.com", "vk.com",
})

# For these relation types, social media sources are never acceptable.
# The set is intentionally conservative — only truly authoritative-only
# relations are listed; news/opinion/market queries intentionally excluded.
_AUTHORITATIVE_ONLY_RELATIONS = frozenset({
    "demographic_population",
    "capital",
    "sci_formula",
    "sci_boiling_point",
    "sci_melting_point",
    "sci_atomic_property",
    "sci_physical_constant",
    "inventor",
    "org_founder",
    "economic_indicator",
})

# Also block social media for stable geographic / historical fact_types.
_AUTHORITATIVE_ONLY_FACT_TYPES = frozenset({
    "scientific", "historical",
})


def _source_blocked_for_query(source: str, query_result: QueryResult) -> bool:
    """
    Returns True when the evidence source should be hard-blocked for this query.
    Currently enforces: social media domains are disallowed for authoritative
    factual relations (demographic, scientific, geographic, economic).
    """
    if not source:
        return False
    source_lower = source.lower()
    is_social = any(domain in source_lower for domain in _SOCIAL_MEDIA_DOMAINS)
    if not is_social:
        return False
    relation = (query_result.relation_type or "").lower()
    fact_type = (query_result.fact_type or "").lower()
    if relation in _AUTHORITATIVE_ONLY_RELATIONS:
        return True
    if fact_type in _AUTHORITATIVE_ONLY_FACT_TYPES:
        return True
    return False


# ---------------------------------------------------------------------------
# Evidence Processor
# ---------------------------------------------------------------------------

class EvidenceProcessor:

    def process(
        self,
        evidence_list: List[Evidence],
        query_result: QueryResult,
    ) -> ProcessedEvidenceSet:
        if not evidence_list:
            logger.info("Evidence processor: no evidence to process")
            return ProcessedEvidenceSet()

        logger.info(f"Evidence processor: processing {len(evidence_list)} items")

        # Domain-relation gate: remove sources that are incompatible with this
        # query's relation type before any scoring is done.
        blocked = [ev for ev in evidence_list if _source_blocked_for_query(ev.source, query_result)]
        if blocked:
            logger.info(
                f"Evidence processor: hard-blocked {len(blocked)} social-media source(s) "
                f"for relation={query_result.relation_type}  "
                f"sources={[ev.source for ev in blocked]}"
            )
        evidence_list = [ev for ev in evidence_list if not _source_blocked_for_query(ev.source, query_result)]
        if not evidence_list:
            logger.info("Evidence processor: no evidence remained after domain gate")
            return ProcessedEvidenceSet()

        processed: List[ProcessedEvidence] = []
        for ev in evidence_list:
            source_text  = ev.raw_text or ev.evidence_text
            claims       = self._extract_claims(source_text)  # Use the fuller extract so contradiction checks do not miss claims outside the chosen snippet.
            freshness    = _freshness_score(ev.timestamp)
            entity_match = self._entity_match_score(source_text, query_result.entities)  # Score entity coverage against the full extract, not just the UI-facing snippet.
            support_text = ev.evidence_text if len((ev.evidence_text or "").strip()) >= 20 else source_text
            support_breakdown = support_signal_breakdown(
                support_text,
                query=query_result.canonical_query,
                entities=query_result.entities,
                fact_type=query_result.fact_type,
                relation_type=query_result.relation_type,
                answer_type=query_result.answer_type,
                draft_hint="",
                time_sensitive=query_result.time_sensitive,
            )
            support = support_breakdown.support_score

            pe = ProcessedEvidence(
                original           = ev,
                claims             = claims,
                freshness_score    = freshness,
                entity_match_score = entity_match,
                support_score      = support,  # Rank by claim support, not just source trust + entity mention.
            )
            processed.append(pe)
            logger.debug(
                f"  [{ev.agent_id}] conf={ev.confidence:.2f}  "
                f"fresh={freshness:.2f}  entity_match={entity_match:.2f}  "
                f"support={support:.2f}  "
                f"composite={pe.composite_score:.2f}  "
                f"text={ev.evidence_text[:60]}..."
            )
            if CONFIG.support_trace_enabled:
                logger.debug(
                    {
                        "query": query_result.canonical_query,
                        "relation": query_result.relation_type,
                        "answer_type": query_result.answer_type,
                        "snippet": support_breakdown.sentence[:120],
                        "query_hits": support_breakdown.query_hits,
                        "entity_match": entity_match,
                        "relation_match": support_breakdown.relation_hits,
                        "answer_score": round(support_breakdown.answer_bonus, 3),
                        "draft_score": round(support_breakdown.draft_bonus, 3),
                        "time_score": round(support_breakdown.relation_adjustment, 3),
                        "intro_penalty": round(support_breakdown.intro_penalty, 3),
                        "entity_only_penalty": round(support_breakdown.entity_only_penalty, 3),
                        "raw_score": round(support_breakdown.raw_score, 3),
                        "support_score": round(support_breakdown.support_score, 3),
                    }
                )

        # Contradiction detection
        self._detect_contradictions(processed)

        has_contradictions = any(p.is_contradicted for p in processed)
        contradiction_summary: Optional[str] = None
        if has_contradictions:
            reasons = [p.contradiction_reason for p in processed if p.contradiction_reason]
            contradiction_summary = "; ".join(sorted(set(reasons)))  # Stable ordering makes debugging repeatable.
            logger.warning(f"  Contradictions detected: {contradiction_summary}")

        result = ProcessedEvidenceSet(
            items                  = processed,
            has_contradictions     = has_contradictions,
            contradiction_summary  = contradiction_summary,
        )
        logger.info(
            f"Evidence processor: done  "
            f"items={len(processed)}  contradictions={has_contradictions}"
        )
        return result

    # ------------------------------------------------------------------
    # Entity validation
    # ------------------------------------------------------------------

    def _entity_match_score(self, text: str, entities: List[str]) -> float:
        """
        Fraction of query entities mentioned in the evidence text.
        Returns 0.5 as neutral if no entities to match.
        """
        if not entities:
            return 0.50
        text_lower = text.lower()
        hits = sum(1 for e in entities if e.lower() in text_lower)
        return hits / len(entities)

    # ------------------------------------------------------------------
    # Claim extraction
    # ------------------------------------------------------------------

    def _extract_claims(self, text: str) -> List[Claim]:
        claims: List[Claim] = []
        for pattern, relation, _ in _CLAIM_PATTERNS:
            for m in re.finditer(pattern, text, re.IGNORECASE):
                groups = [g.strip() for g in m.groups() if g]
                if len(groups) >= 2:
                    claims.append(Claim(
                        subject  = groups[0],
                        relation = relation,
                        value    = groups[-1],
                    ))
        # Dedup by (subject, relation)
        seen: set = set()
        deduped: List[Claim] = []
        for c in claims:
            key = (c.subject.lower(), c.relation)
            if key not in seen:
                seen.add(key)
                deduped.append(c)
        return deduped

    # ------------------------------------------------------------------
    # Contradiction detection
    # ------------------------------------------------------------------

    def _detect_contradictions(self, items: List[ProcessedEvidence]) -> None:
        """
        Simple contradiction detection: compare claims with the same
        (subject, relation) but different values.
        Also flag Agent C items that make factual claims (trust mismatch).
        """
        # Build claim index
        claim_map: Dict[Tuple[str, str], List[Tuple[str, ProcessedEvidence]]] = {}
        for item in items:
            for claim in item.claims:
                if claim.relation == "is_a":
                    # Generic description claims are too noisy for contradiction logic.
                    continue
                # Some relations conflict around the object/event rather than the extracted subject.
                key = self._contradiction_key(claim)
                compare_value = self._contradiction_value(claim)
                claim_map.setdefault(key, []).append((compare_value, item))

        # Flag contradictions
        for key, value_items in claim_map.items():
            values = set(v for v, _ in value_items)
            if len(values) > 1:
                reason = f"Conflicting values for ({key[0]}, {key[1]}): {values}"
                for _, item in value_items:
                    item.is_contradicted = True
                    item.contradiction_reason = reason

        # Flag Agent C items that factually contradict Agent A/B claims.
        # Previously any Agent C item that made *any* non-is_a claim was
        # immediately marked contradicted, even when it agreed with A/B.
        # Now we only flag C when its claim value actually differs from A/B's
        # value for the same (subject/object, relation) key.
        agent_c_items = [i for i in items if i.original.agent_id == "C"]
        agent_ab_items = [i for i in items if i.original.agent_id in ("A", "B")]

        if agent_c_items and agent_ab_items:
            # Build a lookup: contradiction_key → set of values seen in A/B
            ab_claim_values: Dict[Tuple[str, str], set] = {}
            for ab_item in agent_ab_items:
                for claim in ab_item.claims:
                    if claim.relation == "is_a":
                        continue
                    key = self._contradiction_key(claim)
                    val = self._contradiction_value(claim)
                    ab_claim_values.setdefault(key, set()).add(val)

            for c_item in agent_c_items:
                for c_claim in c_item.claims:
                    if c_claim.relation == "is_a":
                        continue
                    c_key = self._contradiction_key(c_claim)
                    c_val = self._contradiction_value(c_claim)
                    ab_vals = ab_claim_values.get(c_key)
                    # Only contradict if A/B has a claim on the same key with a
                    # *different* value — not merely because C made a factual claim.
                    if ab_vals and c_val not in ab_vals:
                        c_item.is_contradicted = True
                        c_item.contradiction_reason = (
                            f"Agent C claim conflicts with Agent A/B on "
                            f"({c_key[0]}, {c_key[1]}): "
                            f"{c_val!r} vs {ab_vals}"
                        )
                        break  # one conflict is enough to flag the item

    def _contradiction_key(self, claim: Claim) -> Tuple[str, str]:
        # CEO conflicts are org-centric: different people claiming the same company role should clash.
        if claim.relation == "is_ceo_of":
            return (claim.value.lower(), claim.relation)
        # Match-result conflicts are event-centric: different winners for the same event should clash.
        if claim.relation == "won_against":
            return (claim.value.lower(), claim.relation)
        return (claim.subject.lower(), claim.relation)

    def _contradiction_value(self, claim: Claim) -> str:
        # For org/event-centric conflicts, the competing claim is the subject identity.
        if claim.relation in {"is_ceo_of", "won_against"}:
            return claim.subject.lower()
        return claim.value.lower()
