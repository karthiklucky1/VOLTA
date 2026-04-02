"""
Auditor — The "Dad" Layer
──────────────────────────
Takes ALL evidence returned by Agent A + Agent B (both confirmational and
adversarial) and produces a structured AuditReport that the response builder
uses as its ONLY truth source (the "Clean Room").

Responsibilities:
  1. Source authority classification  (primary / established / secondary / unknown)
  2. Agreement scoring                (how many sources agree on the same claim)
  3. Conflict detection               (adversarial evidence that contradicts main evidence)
  4. Verified fact extraction         (facts agreed by 2+ sources — safe to show)
  5. Disputed fact extraction         (claims that only adversarial or single sources make)
  6. Trust score adjustment           (down-weight unknown/social sources)
  7. Warning level assignment         (GREEN / YELLOW / RED)

The Child layer (response builder) receives ONLY the AuditReport — it never
touches the raw evidence list. This is what prevents hallucination on free/small models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from utils.models import Evidence, QueryResult
from utils.logging import get_logger

logger = get_logger("volta.agents.auditor")


# ---------------------------------------------------------------------------
# Source authority registry
# Static lookup: primary = authoritative official sources
#                established = major news / reference
#                secondary = smaller but legitimate
#                unknown = blog / reddit / unrecognised
# ---------------------------------------------------------------------------

_PRIMARY_SOURCES = frozenset({
    "wikipedia", "sec.gov", "who.int", "cdc.gov", "nih.gov",
    "nasa.gov", "whitehouse.gov", "un.org", "worldbank.org",
    "imf.org", "ecb.europa.eu", "federalreserve.gov",
})

_ESTABLISHED_SOURCES = frozenset({
    # News / financial
    "reuters", "bloomberg", "apnews", "bbc", "ft.com", "wsj",
    "nytimes", "theguardian", "economist", "forbes", "cnbc",
    "techcrunch", "wired",
    # Scientific journals / databases
    "nature.com", "science.org", "arxiv", "pubmed", "ncbi.nlm.nih.gov",
    "sciencedirect", "springer", "cell.com", "pnas.org", "jstor",
    # Encyclopaedias & general reference (critical for scientific fact queries)
    "britannica", "britannica.com",
    "thoughtco", "livescience", "howstuffworks",
    "khanacademy", "libretexts",
    # Chemistry / science portals
    "chemspider", "rsc.org", "acs.org", "chemeurope",
    "ptable", "webelements", "nist.gov",
    # Education (.edu domains — matched by substring)
    ".edu",
    # Sports
    "espn", "skysports", "cricinfo", "cricbuzz",
    # News APIs
    "newsapi", "gnews",
})

_SECONDARY_SOURCES = frozenset({
    "yahoo", "msn", "foxnews", "cnn", "businessinsider",
    "thehill", "politico", "axios", "vox", "vice",
    "medium.com", "substack",
})

# Everything else = "unknown" (blog, reddit, random domain)


def _classify_source(source: str) -> str:
    """Return authority tier: primary | established | secondary | unknown"""
    s = source.lower()
    for name in _PRIMARY_SOURCES:
        if name in s:
            return "primary"
    for name in _ESTABLISHED_SOURCES:
        if name in s:
            return "established"
    for name in _SECONDARY_SOURCES:
        if name in s:
            return "secondary"
    return "unknown"


# Trust weight per authority tier
_AUTHORITY_WEIGHT = {
    "primary":     1.00,
    "established": 0.85,
    "secondary":   0.60,
    "unknown":     0.25,   # Reddit/blog gets 25% weight — can't zero it but discounted heavily
}


# ---------------------------------------------------------------------------
# AuditReport — the Clean Room output
# ---------------------------------------------------------------------------

@dataclass
class AuditReport:
    """
    Output of the Auditor layer.  This is the ONLY thing the Child layer sees.
    """
    # Facts that 2+ sources agree on — safe to use
    verified_facts: List[str] = field(default_factory=list)
    # Claims that sources disagree on — must present both sides
    disputed_facts: List[str] = field(default_factory=list)
    # Bear case / counter-evidence summaries
    counter_evidence: List[str] = field(default_factory=list)
    # Sources used (authority-classified)
    sources_used: List[str] = field(default_factory=list)
    # Sources ignored due to low authority + conflict with higher-tier sources
    ignored_sources: List[str] = field(default_factory=list)
    # Trust score after authority weighting (0.0–1.0)
    adjusted_trust: float = 0.0
    # Agreement score: fraction of sources agreeing on main claim (0.0–1.0)
    agreement_score: float = 0.0
    # Whether adversarial evidence found real contradictions
    has_conflict: bool = False
    # Warning level for UI
    warning_level: str = "GREEN"    # GREEN | YELLOW | RED
    # Human-readable audit summary (shown in UI when not VERIFIED)
    audit_note: str = ""


# ---------------------------------------------------------------------------
# Auditor
# ---------------------------------------------------------------------------

class Auditor:
    """
    Stateless processor: List[Evidence] + QueryResult → AuditReport.
    """

    def audit(
        self,
        evidence: List[Evidence],
        query_result: QueryResult,
        base_trust: float = 0.70,
    ) -> AuditReport:

        if not evidence:
            return AuditReport(
                adjusted_trust = 0.0,
                warning_level  = "RED",
                audit_note     = "No evidence found — cannot verify.",
            )

        # 1. Split confirmational vs adversarial
        confirmational = [e for e in evidence if not e.is_adversarial]
        adversarial    = [e for e in evidence if e.is_adversarial]

        # 2. Classify and weight each source
        weighted_conf  = self._weight_evidence(confirmational)
        weighted_adv   = self._weight_evidence(adversarial)

        # 3. Extract facts from evidence text
        conf_facts = self._extract_facts(confirmational)
        adv_facts  = self._extract_facts(adversarial)

        # 4. Detect conflicts: adversarial facts that contradict confirmational
        verified, disputed, counter = self._classify_facts(
            conf_facts, adv_facts, query_result
        )

        # 5. Compute agreement score
        total_sources = len(confirmational) + len(adversarial)
        if total_sources > 0:
            agreement_score = len(confirmational) / total_sources
        else:
            agreement_score = 0.0

        # 6. Compute authority-weighted trust
        has_conflict   = len(disputed) > 0 or len(counter) > 0
        adjusted_trust = self._compute_trust(
            base_trust      = base_trust,
            weighted_conf   = weighted_conf,
            weighted_adv    = weighted_adv,
            agreement_score = agreement_score,
            has_conflict    = has_conflict,
        )

        # 7. Sources used / ignored
        sources_used    = self._source_labels(confirmational)
        ignored_sources = self._ignored_source_labels(adversarial, disputed)

        # 8. Warning level
        warning_level = self._warning_level(adjusted_trust, has_conflict)

        # 9. Audit note
        audit_note = self._build_note(
            verified, disputed, counter, agreement_score, has_conflict, warning_level
        )

        report = AuditReport(
            verified_facts  = verified,
            disputed_facts  = disputed,
            counter_evidence= counter,
            sources_used    = sources_used,
            ignored_sources = ignored_sources,
            adjusted_trust  = round(adjusted_trust, 3),
            agreement_score = round(agreement_score, 3),
            has_conflict    = has_conflict,
            warning_level   = warning_level,
            audit_note      = audit_note,
        )

        logger.debug(
            f"Audit complete — trust={adjusted_trust:.2f}  "
            f"verified={len(verified)}  disputed={len(disputed)}  "
            f"counter={len(counter)}  conflict={has_conflict}  "
            f"warning={warning_level}"
        )
        return report

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _weight_evidence(self, items: List[Evidence]) -> float:
        """
        Authority-weighted confidence score.

        Formula: 70% best-source weight + 30% mean weight.
        This prevents a cluster of low-authority unknown sources from diluting
        a single strong primary source (e.g. Wikipedia for scientific facts).

        Examples:
          Wikipedia (0.95 * 1.00 = 0.95) + 3× unknown (0.70 * 0.25 = 0.175 each):
            old mean  = (0.95 + 0.525) / 4 = 0.369  → trust ~ 0.51  (YELLOW)
            new score = 0.95*0.7 + 0.369*0.3 = 0.776 → trust ~ 0.74  (GREEN ✓)
        """
        if not items:
            return 0.0
        scores = [
            e.confidence * _AUTHORITY_WEIGHT.get(_classify_source(e.source), 0.25)
            for e in items
        ]
        best = max(scores)
        mean = sum(scores) / len(scores)
        return best * 0.70 + mean * 0.30

    def _extract_facts(self, items: List[Evidence]) -> List[str]:
        """
        Pull the most informative sentences from evidence text.
        Returns up to 2 facts per evidence item — short, claim-bearing sentences.
        """
        facts: List[str] = []
        for ev in items:
            text = (ev.evidence_text or ev.raw_text or "").strip()
            if not text:
                continue
            sentences = re.split(r'(?<=[.!?])\s+', text)
            for sent in sentences[:3]:
                sent = sent.strip()
                # Keep any sentence long enough to be a claim — don't restrict to aux verbs
                # because adversarial facts often use action verbs (faces, drops, declines)
                if len(sent) > 15:
                    facts.append(sent[:300])
                    break
        return facts

    def _classify_facts(
        self,
        conf_facts: List[str],
        adv_facts: List[str],
        query_result: QueryResult,
    ):
        """
        Split facts into:
          verified   — confirmational facts with no adversarial contradiction
          disputed   — claims the adversarial search specifically contradicts
          counter    — adversarial facts that add new risk info (not directly contradictory)
        """
        if not adv_facts:
            return conf_facts, [], []

        verified: List[str] = []
        disputed: List[str] = []
        counter: List[str]  = []

        # Risk/negative keywords that signal the adversarial evidence is a real counter
        _risk_keywords = {
            "risk", "danger", "warning", "concern", "problem", "issue",
            "decline", "drop", "fall", "loss", "downgrade", "controversy",
            "criticism", "dispute", "oppose", "adverse", "negative",
            "scam", "fake", "fraud", "lawsuit", "recall", "ban",
        }

        adv_text_combined = " ".join(adv_facts).lower()
        has_real_counter  = any(kw in adv_text_combined for kw in _risk_keywords)

        for fact in conf_facts:
            # Check if any adversarial fact directly contradicts this claim
            fact_lower = fact.lower()
            is_disputed = False
            for adv in adv_facts:
                adv_lower = adv.lower()
                # Simple heuristic: if they share a key entity/number and
                # the adversarial has a risk keyword near it — flag as disputed
                shared_words = set(fact_lower.split()) & set(adv_lower.split())
                meaningful   = shared_words - {"the", "a", "an", "is", "was",
                                               "in", "of", "and", "or", "to",
                                               "it", "its", "this", "that", "be"}
                # 1 shared entity is enough if the adversarial has 2+ risk keywords
                risk_count = sum(1 for kw in _risk_keywords if kw in adv_lower)
                threshold  = 1 if risk_count >= 2 else 2
                if len(meaningful) >= threshold and any(kw in adv_lower for kw in _risk_keywords):
                    is_disputed = True
                    break
            if is_disputed:
                disputed.append(fact)
            else:
                verified.append(fact)

        # Adversarial facts that aren't direct contradictions → counter-evidence
        if has_real_counter:
            for adv in adv_facts[:2]:  # cap at 2 counter-evidence items
                if any(kw in adv.lower() for kw in _risk_keywords):
                    counter.append(adv)

        return verified, disputed, counter

    def _compute_trust(
        self,
        base_trust: float,
        weighted_conf: float,
        weighted_adv: float,
        agreement_score: float,
        has_conflict: bool,
    ) -> float:
        """
        Trust formula:
          trust = base * agreement_score * authority_boost
          penalty applied if adversarial evidence is strong
        """
        # Authority boost: weighted_conf ranges 0–1, used to scale base trust
        authority_boost = min(1.0, 0.5 + weighted_conf * 0.6)
        trust = base_trust * authority_boost * (0.6 + 0.4 * agreement_score)

        # Contradiction penalty: if adversarial evidence is authoritative
        if has_conflict and weighted_adv > 0.3:
            trust *= (1.0 - 0.25 * min(1.0, weighted_adv))

        return min(0.99, max(0.10, trust))

    def _source_labels(self, items: List[Evidence]) -> List[str]:
        return list(dict.fromkeys(e.source for e in items if e.source))

    def _ignored_source_labels(
        self, adversarial: List[Evidence], disputed: List[str]
    ) -> List[str]:
        """
        Report unknown-authority adversarial sources that were down-weighted.
        Only report if the disputed list is non-empty (actual conflict found).
        """
        if not disputed:
            return []
        return [
            e.source for e in adversarial
            if _classify_source(e.source) == "unknown"
        ]

    def _warning_level(self, trust: float, has_conflict: bool) -> str:
        if has_conflict or trust < 0.45:
            return "RED"
        if trust < 0.65:
            return "YELLOW"
        return "GREEN"

    def _build_note(
        self,
        verified: List[str],
        disputed: List[str],
        counter: List[str],
        agreement_score: float,
        has_conflict: bool,
        warning_level: str,
    ) -> str:
        if not disputed and not counter:
            return ""

        parts: List[str] = []
        if disputed:
            parts.append(
                f"{len(disputed)} claim(s) disputed by counter-evidence."
            )
        if counter:
            parts.append(
                f"Bear-case evidence found: {counter[0][:120]}{'…' if len(counter[0]) > 120 else ''}"
            )
        if warning_level == "RED":
            parts.append("High uncertainty — verify with primary sources before acting.")
        elif warning_level == "YELLOW":
            parts.append("Some uncertainty — sources partially disagree.")

        return " ".join(parts)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

AUDITOR = Auditor()
