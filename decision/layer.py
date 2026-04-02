"""
Decision Layer
──────────────
Compares the draft answer against verified evidence and produces a
structured DecisionResult with:

  • state           — VERIFIED | UPDATED | CONFLICTING | LOW_CONFIDENCE |
                      UNABLE_TO_VERIFY | UNVERIFIED
  • trust_score     — aggregate confidence in the final answer
  • ttl_recommendation — how long to cache this result
  • commit_type     — full | provisional | none
  • final_answer    — the answer the UI should show
  • corrected_spans — text spans in the draft that were patched

Agent C output NEVER overrides factual answers — enforced here.
"""

from __future__ import annotations

import time
import re
from typing import List, Optional

from cache.freshness import CACHE_FRESHNESS
from config import CONFIG
from decision.pre_decision_validator import PreDecisionValidator
from utils.embeddings import backend as embedding_backend, semantic_similarity
from utils.trust_store import AdaptiveTrustStore
from utils.models import (
    DecisionResult, DecisionState, DraftAnswer, Evidence, EvidenceHighlight, QueryResult,
)
from utils.helpers import extract_supporting_snippet
from utils.logging import get_logger
from evidence.processor import ProcessedEvidenceSet

logger = get_logger("decision.layer")


class DecisionLayer:
    def __init__(self, trust_store: AdaptiveTrustStore | None = None) -> None:
        self._trust_store = trust_store
        self._validator = PreDecisionValidator(
            price_compactor=self._compact_price_quote_evidence,
            price_check=self._price_quote_evidence_valid,
            economic_check=self._economic_indicator_evidence_valid,
            scientific_check=self._scientific_property_evidence_valid,
            current_role_check=self._current_role_evidence_valid,
        )

    _FORMULA_PATTERN = re.compile(
        r"\b(?:[A-Z][a-z]?\d*|\([A-Za-z0-9]+\)\d*|[·\.]){2,}[+-]?\b"
    )  # H2O, NaCl, Ca(OH)2, CuSO4·5H2O
    _MEASUREMENT_PATTERN = re.compile(
        r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:°\s?[CFK]|°[CFK]|degrees?\s+(?:celsius|fahrenheit|kelvin)|"
        r"m/s|meters?\s+per\s+second|metres?\s+per\s+second|km/s|g/mol|kg/mol|amu|u|daltons?|"
        r"Pa|kPa|bar|atm|eV|nm|J·s|joule(?:s)?\s+second)\b",
        re.IGNORECASE,
    )
    _PLAIN_NUMBER_PATTERN = re.compile(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b")
    _TITLE_NAME_PATTERN = re.compile(
        r"^\s*([A-Z][A-Za-z.'-]+(?:\s+(?:[A-Z][A-Za-z.'-]+|da|de|do|dos|del|van|von|bin|ibn|al)){0,5})\s*[-:–]"
    )
    _INLINE_ROLE_NAME_PATTERN = re.compile(
        r"\b([A-Z][A-Za-z.'-]+(?:\s+(?:[A-Z][A-Za-z.'-]+|da|de|do|dos|del|van|von|bin|ibn|al)){1,5})\b"
        r".{0,90}\b(?:chief executive officer|ceo|cfo|president|prime minister|chief minister|head of state)\b",
        re.IGNORECASE,
    )
    # Extracts a numeric value (with optional unit) for economic indicator queries.
    # Handles: "6.9 billion USD", "3.2%", "74,000", "$1.2 trillion"
    _ECONOMIC_VALUE_PATTERN = re.compile(
        r"(?:USD\s*|US\$\s*|\$\s*|EUR\s*|€\s*|GBP\s*|£\s*)?"
        r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?)"
        r"(?:\s*(?:billion|trillion|million|thousand))?"
        r"(?:\s*(?:USD|US dollars?|euros?|GBP|percent|%))?",
        re.IGNORECASE,
    )
    # Matches a richer "X billion USD" / "X%" form preferred for display
    _ECONOMIC_RICH_VALUE_PATTERN = re.compile(
        r"(?:USD\s*|US\$\s*|\$\s*|€\s*|£\s*)?"
        r"\d{1,3}(?:,\d{3})*(?:\.\d+)?"
        r"(?:\s*(?:billion|trillion|million|thousand))?"
        r"(?:\s*(?:USD|US dollars?|euros?|GBP|percent|%))?",
        re.IGNORECASE,
    )
    _PRICE_RICH_VALUE_PATTERN = re.compile(
        r"(?:US\$\s*|USD\s*|\$\s*|€\s*|EUR\s*|£\s*|GBP\s*)\d{1,3}(?:,\d{3})*(?:\.\d+)?"
        r"|\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:USD|US dollars?|EUR|euros?|GBP)\b",
        re.IGNORECASE,
    )
    _PRICE_CHANGE_PATTERN = re.compile(
        r"([+-]?\d+(?:\.\d+)?\s*(?:%|percent))",
        re.IGNORECASE,
    )
    _PRICE_TIME_PATTERN = re.compile(
        r"\b(?:as of|updated|at)\s+([A-Z][a-z]{2,9}\s+\d{1,2},?\s+\d{4}(?:,\s+\d{1,2}:\d{2}\s*(?:AM|PM)?(?:\s*[A-Z]{2,4})?)?"
        r"|\d{1,2}:\d{2}\s*(?:AM|PM)?(?:\s*[A-Z]{2,4})?|market close today|today|now|currently)\b",
        re.IGNORECASE,
    )

    _INLINE_FOUNDER_PATTERN = re.compile(
        r"\bfounded(?: in \d{4})? by ([A-Z][A-Za-z.'-]+(?:\s+(?:and|,)\s*[A-Z][A-Za-z.'-]+|"
        r"(?:\s+(?:[A-Z][A-Za-z.'-]+|da|de|do|dos|del|van|von|bin|ibn|al))+){0,6})",
        re.IGNORECASE,
    )
    # Structural guard: evidence text must contain at least one role-holder keyword
    # before we attempt person-name extraction for org_leader / head_of_state branches.
    # Without this guard, a Wikipedia "List of heads of government" article fetched
    # for an unrelated query (e.g. GDP) would produce nonsense like
    # "Prince X is the head of state of GDP".
    _ROLE_EVIDENCE_SIGNAL = re.compile(
        r"\b(?:president|prime minister|premier|chancellor|chief minister|"
        r"chief executive(?: officer)?|ceo|chief financial(?: officer)?|cfo|"
        r"head of state|head of government|minister president|governor(?:-general)?|"
        r"secretary(?:-general)?)\b",
        re.IGNORECASE,
    )

    def _scientific_property_evidence_valid(self, qr: QueryResult, evidence_text: str) -> bool:
        """
        Structural check: evidence must contain a formula pattern for sci_formula queries
        and a number+unit pattern for measurement queries.
        Uses compiled regex patterns — not keyword scoring.
        """
        rel = (qr.relation_type or "").lower()
        query_text = (qr.raw_query or qr.canonical_query or "").lower()
        if rel == "sci_formula":
            return bool(self._FORMULA_PATTERN.search(evidence_text))
        if rel in {"sci_boiling_point", "sci_melting_point"}:
            return bool(self._MEASUREMENT_PATTERN.search(evidence_text))
        if rel == "sci_atomic_property":
            if "atomic number" in query_text:
                return bool(re.search(r"\batomic number\b.*?\b\d+\b", evidence_text, re.IGNORECASE))
            return bool(
                self._MEASUREMENT_PATTERN.search(evidence_text)
                or re.search(r"\b(?:atomic mass|atomic weight|molecular weight|molar mass)\b.*?\b\d+(?:\.\d+)?\b", evidence_text, re.IGNORECASE)
            )
        if rel == "sci_physical_constant":
            if "speed of light" in query_text:
                return bool(
                    re.search(
                        r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:m/s|meters?\s+per\s+second|metres?\s+per\s+second|km/s)\b",
                        evidence_text,
                        re.IGNORECASE,
                    )
                )
            return bool(self._MEASUREMENT_PATTERN.search(evidence_text) or self._PLAIN_NUMBER_PATTERN.search(evidence_text))
        if rel == "demographic_population":
            return bool(
                re.search(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|trillion)\b", evidence_text, re.IGNORECASE)
                or re.search(r"\bpopulation\b.*?\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b", evidence_text, re.IGNORECASE)
            )
        return True

    def _role_label(self, qr: QueryResult) -> str:
        target = (qr.target_variable or "").lower()
        raw = (qr.raw_query or qr.canonical_query or "").lower()
        if target == "ceo":
            return "CEO"
        if target == "cfo":
            return "CFO"
        if target == "chief_minister":
            return "chief minister"
        if target == "head_of_state":
            if "prime minister" in raw or "pm of" in raw:
                return "prime minister"
            if "president" in raw:
                return "president"
            return "head of state"
        return "leader"

    def _subject_label(self, qr: QueryResult) -> str:
        return (
            qr.linked_entities.get("subject")
            or (qr.entities[0] if qr.entities else "")
        )

    def _clean_person_name(self, value: str) -> str:
        candidate = re.sub(r"\s+", " ", (value or "").strip(" .,:;|-"))
        if not candidate:
            return ""
        lowered = candidate.lower()
        banned = {
            "president", "prime minister", "chief minister", "chief executive officer",
            "ceo", "cfo", "head of state", "investor relations", "board",
            "baiduwiki", "wikipedia", "company", "republic", "technoking",
        }
        if any(token in lowered for token in banned):
            return ""
        words = candidate.split()
        if len(words) < 2 or len(words) > 6:
            return ""
        return candidate

    def _extract_person_name(self, evidence_text: str) -> str:
        text = (evidence_text or "").strip()
        if not text:
            return ""
        title_match = self._TITLE_NAME_PATTERN.search(text)
        if title_match:
            cleaned = self._clean_person_name(title_match.group(1))
            if cleaned:
                return cleaned
        inline_match = self._INLINE_ROLE_NAME_PATTERN.search(text)
        if inline_match:
            cleaned = self._clean_person_name(inline_match.group(1))
            if cleaned:
                return cleaned
        return ""

    def _extract_measurement_text(self, evidence_text: str) -> str:
        match = self._MEASUREMENT_PATTERN.search(evidence_text or "")
        return match.group(0).strip() if match else ""

    def _extract_population_text(self, evidence_text: str) -> str:
        text = evidence_text or ""
        rich = re.search(
            r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|trillion)\b",
            text,
            re.IGNORECASE,
        )
        if rich:
            return rich.group(0).strip()
        plain = re.search(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b", text)
        return plain.group(0).strip() if plain else ""

    def _extract_formula_text(self, evidence_text: str) -> str:
        match = self._FORMULA_PATTERN.search(evidence_text or "")
        return match.group(0).strip() if match else ""

    def _extract_capital_value(self, evidence_text: str) -> str:
        text = evidence_text or ""
        patterns = [
            r"\bcapital(?: city)? of [^.,;:]{0,60}? is ([A-Z][A-Za-z .'-]+)",
            r"\bits capital(?: city)? is ([A-Z][A-Za-z .'-]+)",
            r"\b([A-Z][A-Za-z .'-]+) is the capital(?: city)? of\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return re.sub(r"\s+", " ", match.group(1)).strip(" .,:;")
        return ""

    def _extract_economic_value(self, evidence_text: str, query_raw: str = "") -> str:
        """
        Extract the most prominent economic value from evidence text.
        Prefers values that appear near the economic keyword (GDP, inflation, etc.)
        to avoid grabbing an unrelated year or ranking number.
        """
        text = (evidence_text or "").strip()
        if not text:
            return ""
        keywords = self._economic_measure_keywords(query_raw)
        requires_percent = self._economic_measure_requires_percent(query_raw)

        for keyword in keywords:
            for match in re.finditer(rf"\b{re.escape(keyword)}\b", text, re.IGNORECASE):
                window = text[match.start():match.start() + 220]
                if requires_percent:
                    pct = re.search(r"\b\d{1,3}(?:\.\d+)?\s*(?:percent|%)\b", window, re.IGNORECASE)
                    if pct:
                        return pct.group(0).strip()
                rich = self._ECONOMIC_RICH_VALUE_PATTERN.search(window)
                if rich:
                    return rich.group(0).strip()

        if requires_percent and any(keyword in text.lower() for keyword in keywords):
            pct = re.search(r"\b\d{1,3}(?:\.\d+)?\s*(?:percent|%)\b", text, re.IGNORECASE)
            if pct:
                return pct.group(0).strip()
        return ""

    def _economic_measure_keywords(self, query_raw: str) -> tuple[str, ...]:
        query_lower = (query_raw or "").lower()
        if "gdp per capita" in query_lower or "per capita" in query_lower:
            return ("gdp per capita", "gross domestic product per capita", "per capita")
        if "gdp" in query_lower or "gross domestic product" in query_lower:
            return ("gdp", "gross domestic product")
        if "inflation" in query_lower or "consumer price index" in query_lower or re.search(r"\bcpi\b", query_lower):
            return ("inflation", "inflation rate", "consumer price index", "cpi")
        if "unemployment" in query_lower or "jobless" in query_lower:
            return ("unemployment", "unemployment rate", "jobless rate")
        if "interest rate" in query_lower or "repo rate" in query_lower or "base rate" in query_lower:
            return ("interest rate", "repo rate", "base rate")
        if "exchange rate" in query_lower or "forex" in query_lower:
            return ("exchange rate", "forex")
        if "trade balance" in query_lower or "trade deficit" in query_lower or "trade surplus" in query_lower:
            return ("trade balance", "trade deficit", "trade surplus")
        if "national debt" in query_lower or "public debt" in query_lower:
            return ("national debt", "public debt")
        return ("economic",)

    def _economic_measure_requires_percent(self, query_raw: str) -> bool:
        query_lower = (query_raw or "").lower()
        return bool(
            re.search(
                r"\b(inflation|unemployment|jobless|interest rate|repo rate|base rate|growth rate)\b",
                query_lower,
                re.IGNORECASE,
            )
        )

    def _extract_price_quote_value(self, evidence_text: str) -> str:
        text = (evidence_text or "").strip()
        if not text:
            return ""
        keyword_window = re.search(
            r"\b(?:price|quote|trading at|last price|current price|mark price|spot price)\b.{0,40}?"
            r"((?:US\$\s*|USD\s*|\$\s*|€\s*|EUR\s*|£\s*|GBP\s*)\d{1,3}(?:,\d{3})*(?:\.\d+)?)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if keyword_window:
            return keyword_window.group(1).strip()
        match = self._PRICE_RICH_VALUE_PATTERN.search(text)
        return match.group(0).strip() if match else ""

    def _extract_price_quote_change(self, evidence_text: str) -> str:
        text = (evidence_text or "").strip()
        if not text:
            return ""
        for marker in ("change", "up", "down", "gain", "loss", "rose", "fell"):
            pos = text.lower().find(marker)
            if pos >= 0:
                window = text[pos:pos + 80]
                match = self._PRICE_CHANGE_PATTERN.search(window)
                if match:
                    return match.group(1).strip()
        return ""

    def _extract_price_quote_timestamp(self, evidence_text: str) -> str:
        text = (evidence_text or "").strip()
        if not text:
            return ""
        match = self._PRICE_TIME_PATTERN.search(text)
        return match.group(1).strip() if match else ""

    def _compact_price_quote_evidence(
        self,
        qr: QueryResult,
        evidence_text: str,
        raw_text: str = "",
    ) -> str:
        if (qr.relation_type or "").lower() != "price_quote":
            return evidence_text
        original = (evidence_text or "").strip()
        source_text = (raw_text or original or "").strip()
        price = self._extract_price_quote_value(source_text)
        if not price:
            return original
        noisy = (
            len(original) > 300
            or "\n" in original
            or "```" in original
            or "|" in original
            or "#" in original
        )
        if not noisy:
            return original
        subject = self._subject_label(qr)
        change = self._extract_price_quote_change(source_text)
        timestamp = self._extract_price_quote_timestamp(source_text)
        parts = [f"{subject} is trading at {price}" if subject else f"The current price is {price}"]
        if change:
            parts.append(f"Change: {change}")
        if timestamp:
            parts.append(f"As of {timestamp}")
        return ". ".join(parts).strip() + "."

    def _price_quote_evidence_valid(self, qr: QueryResult, evidence_text: str) -> bool:
        return bool(self._extract_price_quote_value(evidence_text))

    def _economic_indicator_evidence_valid(self, qr: QueryResult, evidence_text: str) -> bool:
        text_lower = (evidence_text or "").lower()
        keywords = self._economic_measure_keywords(qr.raw_query or qr.canonical_query or "")
        if not any(keyword in text_lower for keyword in keywords):
            return False
        return bool(self._extract_economic_value(evidence_text, qr.raw_query or qr.canonical_query or ""))

    def _economic_measure_label(self, qr: "QueryResult") -> str:
        """Return a human-readable measure label from the raw query."""
        raw = (qr.raw_query or qr.canonical_query or "").lower()
        if "gdp per capita" in raw or "per capita" in raw:
            return "GDP per capita"
        if "gdp" in raw or "gross domestic product" in raw:
            return "GDP"
        if "inflation" in raw:
            return "inflation rate"
        if "unemployment" in raw or "jobless" in raw:
            return "unemployment rate"
        if "exchange rate" in raw or "forex" in raw:
            return "exchange rate"
        if "interest rate" in raw or "repo rate" in raw or "base rate" in raw:
            return "interest rate"
        if "trade deficit" in raw or "trade surplus" in raw or "trade balance" in raw:
            return "trade balance"
        if "national debt" in raw or "public debt" in raw:
            return "national debt"
        if "cpi" in raw or "consumer price" in raw:
            return "consumer price index (CPI)"
        return "economic indicator"

    def _extract_founder_text(self, evidence_text: str) -> str:
        text = evidence_text or ""
        match = self._INLINE_FOUNDER_PATTERN.search(text)
        if not match:
            return ""
        names = re.sub(r"\s+", " ", match.group(1)).strip(" .,:;")
        return names

    def _render_answer_from_evidence(
        self,
        qr: QueryResult,
        evidence_text: str,
    ) -> str:
        text = (evidence_text or "").strip()
        if not text:
            return text
        relation = (qr.relation_type or "").lower()
        subject = self._subject_label(qr)

        # Economic indicator branch — must be checked BEFORE role-holder branches
        # so that "GDP of Liechtenstein" never falls into the person-extraction path.
        if relation == "price_quote":
            compacted = self._compact_price_quote_evidence(qr, text, text)
            price = self._extract_price_quote_value(compacted)
            if price and subject:
                change = self._extract_price_quote_change(compacted)
                timestamp = self._extract_price_quote_timestamp(compacted)
                answer = f"The stock price of {subject} is {price}"
                if change:
                    answer += f" ({change})"
                if timestamp:
                    answer += f" as of {timestamp}"
                return answer + "."
            if price:
                return f"The current price is {price}."
            return compacted

        if relation == "economic_indicator":
            measure = self._economic_measure_label(qr)
            value   = self._extract_economic_value(text, qr.raw_query or qr.canonical_query or "")
            if value and subject:
                return f"The {measure} of {subject} is {value}."
            if value:
                return f"The {measure} is {value}."
            # No value extractable — return the best evidence sentence as-is
            return text

        if relation in {"org_leader", "org_finance_leader", "head_of_state", "chief_minister"}:
            # Structural guard: only attempt person extraction when the evidence text
            # actually discusses a role-holder (contains title keywords).
            # This prevents catastrophic rendering when evidence from a wrong article
            # (e.g. "List of heads of government of Liechtenstein") is accidentally
            # used for an unrelated query like "GDP of Liechtenstein".
            if not self._ROLE_EVIDENCE_SIGNAL.search(text):
                logger.debug(
                    "render: role-evidence signal absent for relation=%s — "
                    "skipping person extraction, returning raw snippet",
                    relation,
                )
                return text
            person = self._extract_person_name(text)
            role = self._role_label(qr)
            if person and subject:
                prefix = "current " if qr.verifiability == "current_state" else ""
                return f"{person} is the {prefix}{role} of {subject}.".replace("  ", " ")
            if person:
                return f"{person}."

        if relation == "org_founder":
            founders = self._extract_founder_text(text)
            if founders and subject:
                return f"{founders} founded {subject}."
            if founders:
                return founders

        if relation == "capital":
            capital = self._extract_capital_value(text)
            if capital and subject:
                return f"{capital} is the capital of {subject}."
            if capital:
                return f"{capital}."

        if relation == "sci_formula":
            formula = self._extract_formula_text(text)
            if formula and subject:
                return f"The chemical formula of {subject} is {formula}."
            if formula:
                return formula

        if relation == "sci_boiling_point":
            measurement = self._extract_measurement_text(text)
            if measurement and subject:
                return f"The boiling point of {subject} is {measurement}."
            if measurement:
                return measurement

        if relation == "sci_melting_point":
            measurement = self._extract_measurement_text(text)
            if measurement and subject:
                return f"The melting point of {subject} is {measurement}."
            if measurement:
                return measurement

        if relation == "sci_atomic_property":
            number = self._PLAIN_NUMBER_PATTERN.search(text)
            if number and subject and "atomic number" in (qr.raw_query or qr.canonical_query or "").lower():
                return f"The atomic number of {subject} is {number.group(0)}."

        if relation == "sci_physical_constant":
            measurement = self._extract_measurement_text(text)
            if measurement and subject:
                return f"The value for {subject} is {measurement}."
            if measurement:
                return measurement

        if relation == "demographic_population":
            population = self._extract_population_text(text)
            if population and subject:
                return f"The population of {subject} is approximately {population}."
            if population:
                return population

        return text

    def _current_role_evidence_valid(self, qr: QueryResult, evidence_text: str) -> bool:
        relation = (qr.relation_type or "").lower()
        if qr.verifiability != "current_state":
            return True
        if relation not in {"org_leader", "org_finance_leader", "head_of_state", "chief_minister"}:
            return True
        if not self._extract_person_name(evidence_text):
            return False
        has_current = self._has_current_indicators(evidence_text)
        has_stale = self._has_stale_markers(evidence_text)
        return has_current or not has_stale

    def _requires_sports_api_evidence(self, qr: QueryResult) -> bool:
        """
        Sports result/score queries must be backed by a structured sports API (agent_id=B).
        Agent A (Wikipedia) only knows history/champion summaries — not live boards or last-match results.
        This is a structural signal check, not keyword matching.
        """
        return (
            qr.fact_type == "sports_live"
            and qr.relation_type in {"winner", "live_score"}
        )

    def _has_authoritative_negative(
        self, evidence_set: ProcessedEvidenceSet, qr: QueryResult
    ) -> bool:
        """
        Returns True if a structured API (agent_id=B) explicitly reported no result
        for a sports_live query. The [NO_RESULT] sentinel is set by Agent B when the
        sports API was called successfully but found no matching game.
        """
        if qr.fact_type != "sports_live":
            return False
        return any(
            item.original.agent_id == "B"
            and item.original.evidence_text.startswith("[NO_RESULT]")
            for item in evidence_set.items
        )

    def decide(
        self,
        query_result: QueryResult,
        draft: DraftAnswer,
        evidence_set: ProcessedEvidenceSet,
        verification_ran: bool,
    ) -> DecisionResult:
        """
        Core decision logic.  Returns a complete DecisionResult.
        """
        # --- Case 1: No verification ran at all ---
        if not verification_ran:
            # Safety rail: low-confidence drafts should never look "normal" when unverified.
            if self._draft_is_low_confidence(draft):
                return self._low_confidence(draft, "Low-confidence draft was not verified")
            # Opinion / creative / speculative queries intentionally skip verification —
            # label them SPECULATIVE so the UI shows "≈ Speculative" instead of "— Unverified".
            if query_result.intent in {"opinion", "creative"} or query_result.verifiability == "speculative":
                return self._speculative(draft, "No verification for opinion/creative query")
            return self._unverified(draft, query_result)

        # --- Case 2: Verification ran but returned nothing ---
        if not evidence_set.items:
            # Opinion/creative queries intentionally produce no evidence — label as Speculative.
            if query_result.intent in {"opinion", "creative"} or query_result.verifiability == "speculative":
                return self._speculative(draft, "No verification for opinion/creative query")
            # Safety rail: if verification failed and the draft is shaky, downgrade the response.
            if self._draft_is_low_confidence(draft):
                return self._low_confidence(
                    draft,
                    "Verification failed or returned no usable evidence for a low-confidence draft",
                )
            return self._unable_to_verify(draft, query_result)

        # Authoritative negative: structured sports API found no game → stop, do not promote weaker search evidence
        if self._has_authoritative_negative(evidence_set, query_result):
            logger.info(
                "Decision: authoritative API negative from Agent B — returning UNABLE_TO_VERIFY "
                "instead of falling through to weaker search evidence"
            )
            return self._unable_to_verify(draft, query_result)

        # --- Case 3: Pick the best non-contradicted evidence only ---
        best = evidence_set.best
        if best is None:
            if evidence_set.has_contradictions:
                # Surface source disagreement instead of pretending we merely lacked evidence.
                return self._conflicting_only(
                    draft,
                    evidence_set.contradiction_summary or "Sources disagree and no reliable winner emerged",
                    evidence_set,
                )
            # Safety rail: contradictory/filtered evidence should not silently fall back to a shaky draft.
            if self._draft_is_low_confidence(draft):
                return self._low_confidence(
                    draft,
                    "No reliable evidence survived ranking for a low-confidence draft",
                )
            return self._unable_to_verify(draft, query_result)

        # For live/market queries prefer Agent B (live APIs) over Agent A (Wikipedia).
        # Wikipedia returns a company description ("Tesla is an EV manufacturer...")
        # instead of the actual live price — Agent B has the right answer here.
        _LIVE_FACT_TYPES = {"market", "sports_live", "news_live"}
        _LIVE_AGENT_B_RELATIONS = {"price_quote", "live_score", "news_update"}
        if (
            query_result.fact_type in _LIVE_FACT_TYPES
            and (
                query_result.relation_type in _LIVE_AGENT_B_RELATIONS
                or query_result.relation_type == "unknown"
            )
            and best.original.agent_id == "A"
        ):
            b_evidence = [
                p for p in evidence_set.non_contradicted
                if p.original.agent_id == "B"
            ]
            if b_evidence:
                best = max(b_evidence, key=lambda x: x.composite_score)
                logger.info(
                    f"Decision: live fact_type={query_result.fact_type} — "
                    f"preferring Agent B over Agent A  "
                    f"source={best.original.source!r}"
                )
                evidence_text = best.original.evidence_text
                agent_trust   = self._agent_trust(best.original.agent_id, best.original.source)
                evidence_conf = best.original.confidence
                freshness     = best.freshness_score
                trust_score   = self._compute_trust(agent_trust, evidence_conf, freshness)
                sim           = self._semantic_similarity(draft.text, evidence_text)

        # Enforce: Agent C cannot override factual answers
        if best.original.agent_id == "C" and query_result.intent != "opinion":
            logger.warning(
                "Decision: best evidence is from Agent C but intent is not opinion — "
                "falling back to next non-C evidence"
            )
            non_c = [
                p for p in evidence_set.non_contradicted
                if p.original.agent_id != "C"
            ]
            best = max(non_c, key=lambda x: x.composite_score) if non_c else None
            if best is None:
                if evidence_set.has_contradictions:
                    return self._conflicting_only(
                        draft,
                        evidence_set.contradiction_summary or "Only contradictory social evidence remained",
                        evidence_set,
                    )
                return self._unable_to_verify(draft, query_result)

        # Sports winner+current guard: require structured API evidence (agent_id=B)
        # Wikipedia (agent_id=A) only has season/champion summaries, not last-match results
        if self._requires_sports_api_evidence(query_result) and best.original.agent_id != "B":
            b_sports = [
                p for p in evidence_set.non_contradicted
                if p.original.agent_id == "B"
            ]
            if b_sports:
                best = max(b_sports, key=lambda x: x.composite_score)
                evidence_text = best.original.evidence_text
                agent_trust = self._agent_trust(best.original.agent_id, best.original.source)
                evidence_conf = best.original.confidence
                freshness = best.freshness_score
                trust_score = self._compute_trust(agent_trust, evidence_conf, freshness)
                sim = self._semantic_similarity(draft.text, evidence_text)
            else:
                logger.info(
                    "Decision: sports winner+current — no agent_id=B evidence available, "
                    "refusing to verify from Wikipedia-only evidence"
                )
                return self._unable_to_verify(draft, query_result)

        # For stable direct facts, prefer the higher-trust encyclopedic source when it
        # still supports the relation. This keeps capitals/founders/science from being
        # verified off low-tier web snippets when Wikipedia already answered the claim.
        if (
            query_result.verifiability == "ground_truth"
            and query_result.relation_type in {
                "capital", "inventor", "org_founder",
                "sci_formula", "sci_boiling_point", "sci_melting_point",
                "sci_atomic_property", "sci_physical_constant", "demographic_population",
            }
            and best.original.agent_id != "A"
        ):
            a_candidates = [
                p for p in evidence_set.non_contradicted
                if p.original.agent_id == "A" and p.support_score >= 0.30
            ]
            if a_candidates:
                best = max(
                    a_candidates,
                    key=lambda item: (item.support_score, item.original.confidence, item.composite_score),
                )
                logger.info(
                    f"Decision: stable direct fact — preferring Agent A authoritative source "
                    f"source={best.original.source!r}"
                )

        validation = self._validator.validate(query_result, evidence_set)
        if validation.rejected:
            logger.info(
                "Decision: pre-decision validator rejected sources=%s",
                [f"{item.source}:{item.reason}" for item in validation.rejected],
            )
        evidence_set = validation.evidence_set
        best = evidence_set.best
        if best is None:
            if evidence_set.has_contradictions:
                return self._conflicting_only(
                    draft,
                    evidence_set.contradiction_summary or "No structurally valid winner remained after validation",
                    evidence_set,
                )
            if self._draft_is_low_confidence(draft):
                return self._low_confidence(
                    draft,
                    "No structurally valid evidence remained after validation",
                )
            return self._unable_to_verify(draft, query_result)

        evidence_text   = best.original.evidence_text
        agent_trust     = self._agent_trust(best.original.agent_id, best.original.source)
        evidence_conf   = best.original.confidence
        freshness       = best.freshness_score
        trust_score     = self._compute_trust(agent_trust, evidence_conf, freshness)

        # Semantic similarity between draft and best evidence
        sim = self._semantic_similarity(draft.text, evidence_text)
        draft_negated_by_evidence = self._draft_contradicted_by_negation(
            draft.text,
            evidence_text,
        )

        min_support = self._minimum_support_score(query_result)
        if best.support_score < min_support:
            stronger = [
                item
                for item in evidence_set.non_contradicted
                if item.support_score >= min_support
            ]
            if stronger:
                # Prefer candidates that actually support the normalized relation over generic entity mentions.
                best = max(stronger, key=lambda item: (item.support_score, item.composite_score))
                evidence_text = best.original.evidence_text
                agent_trust = self._agent_trust(best.original.agent_id, best.original.source)
                evidence_conf = best.original.confidence
                freshness = best.freshness_score
                trust_score = self._compute_trust(agent_trust, evidence_conf, freshness)
                sim = self._semantic_similarity(draft.text, evidence_text)
            elif query_result.relation_type != "unknown":
                logger.info(
                    f"Decision: insufficient relation support  "
                    f"relation={query_result.relation_type} support={best.support_score:.3f} "
                    f"required={min_support:.3f}"
                )
                if self._draft_is_low_confidence(draft):
                    return self._low_confidence(
                        draft,
                        "Evidence found, but none of it directly supported the queried relation",
                )
                return self._unable_to_verify(draft, query_result)

        preferred_fresh = self._prefer_current_state_candidate(
            query_result,
            best,
            evidence_set.non_contradicted,
            min_support,
        )
        if preferred_fresh is not best:
            best = preferred_fresh
            evidence_text = best.original.evidence_text
            agent_trust = self._agent_trust(best.original.agent_id, best.original.source)
            evidence_conf = best.original.confidence
            freshness = best.freshness_score
            trust_score = self._compute_trust(agent_trust, evidence_conf, freshness)
            sim = self._semantic_similarity(draft.text, evidence_text)

        freshness_penalty_reason = None
        freshness_multiplier = self._freshness_multiplier(query_result, evidence_text, freshness)
        if freshness_multiplier < 1.0:
            trust_score *= freshness_multiplier  # Heavy freshness penalty prevents stale current facts from being promoted.
            freshness_penalty_reason = self._freshness_penalty_reason(query_result, evidence_text, freshness)
        elif freshness_multiplier > 1.0:
            trust_score = min(1.0, trust_score * freshness_multiplier)

        if freshness_penalty_reason:
            logger.info(
                f"Decision: freshness gate tripped  relation={query_result.relation_type}  "
                f"freshness={freshness:.2f}  trust={trust_score:.3f}  reason={freshness_penalty_reason}"
            )
            if self._draft_is_low_confidence(draft) or self._draft_is_uncertainty_refusal(draft.text):
                return self._low_confidence(draft, freshness_penalty_reason)
            return self._unable_to_verify(draft, query_result)

        winner_margin = self._winner_margin(best, evidence_set.non_contradicted)
        if (
            evidence_set.has_contradictions
            and winner_margin < CONFIG.verification.conflict_score_margin
        ):
            return self._conflicting(
                draft,
                evidence_text,
                trust_score,
                query_result,
                (
                    evidence_set.contradiction_summary
                    or f"Top evidence is too close to conflicting evidence (margin={winner_margin:.2f})"
                ),
                [best.original],
                evidence_highlights=self._highlights_from_evidence([best.original]),
                conflict_highlights=self._highlights_from_processed(
                    evidence_set.top_contradictions(limit=2)
                ),
            )

        logger.info(
            f"Decision: sim={sim:.3f}  trust={trust_score:.3f}  "
            f"agent={best.original.agent_id}  support={best.support_score:.3f}  "
            f"freshness={freshness:.2f}  "
            f"contradictions={evidence_set.has_contradictions}"
        )
        rendered_answer = self._render_answer_from_evidence(query_result, evidence_text)

        # --- Special path A: Live / market query answered by Agent B ---
        # The draft often says "I'm not aware of the current price …" for live
        # queries, giving near-zero similarity to the actual price/score string.
        # When Agent B explicitly won the live-data preference contest and has
        # sufficient trust, promote its answer directly — don't require draft
        # similarity that can never be achieved against a live datum.
        if (
            query_result.fact_type in _LIVE_FACT_TYPES
            and (
                query_result.relation_type in _LIVE_AGENT_B_RELATIONS
                or query_result.relation_type == "unknown"
            )
            and best.original.agent_id == "B"
            and trust_score >= CONFIG.decision.update_min_trust
            and not evidence_set.has_contradictions
        ):
            # If the draft's key content is already confirmed by the live evidence,
            # show VERIFIED rather than silently re-labelling a correct answer as UPDATED.
            _draft_already_correct = (
                not self._draft_is_uncertainty_refusal(draft.text)
                and self._content_token_coverage(draft.text, evidence_text) >= 0.55
                and not draft_negated_by_evidence
            )
            if _draft_already_correct:
                logger.info(
                    f"Decision: LIVE AGENT-B FAST PATH (draft confirmed)  "
                    f"fact_type={query_result.fact_type}  trust={trust_score:.3f}"
                )
                return DecisionResult(
                    state              = DecisionState.VERIFIED,
                    final_answer       = draft.text,
                    original_draft     = draft.text,
                    trust_score        = trust_score,
                    ttl_recommendation = self._ttl(query_result.fact_type, "full", query_result.relation_type),
                    commit_type        = "full",
                    evidence_used      = [best.original],
                    evidence_highlights = self._highlights_from_evidence([best.original]),
                )
            logger.info(
                f"Decision: LIVE AGENT-B FAST PATH  "
                f"fact_type={query_result.fact_type}  trust={trust_score:.3f}"
            )
            corrected = self._find_corrected_spans(draft.text, evidence_text)
            return DecisionResult(
                state              = DecisionState.UPDATED,
                final_answer       = rendered_answer,
                original_draft     = draft.text,
                trust_score        = trust_score,
                ttl_recommendation = self._ttl(query_result.fact_type, "full", query_result.relation_type),
                commit_type        = "full",
                corrected_spans    = corrected,
                evidence_used      = [best.original],
                evidence_highlights = self._highlights_from_evidence([best.original]),
            )

        # --- Special path B: Short draft answer found verbatim in evidence ---
        # Handles cases like draft="Berlin." vs a long Wikipedia article that
        # contains "Berlin" — cosine similarity is low against a long doc, but
        # the answer is provably correct because it appears inside the evidence.
        draft_core = draft.text.strip().rstrip(".").lower()
        if (
            self._is_short_supported_answer(draft.text, evidence_text)
            and not draft_negated_by_evidence
            and not evidence_set.has_contradictions
        ):
            logger.info(
                f"Decision: SHORT-ANSWER VERIFIED  "
                f"draft_core={draft_core!r}  trust={trust_score:.3f}"
            )
            return DecisionResult(
                state              = DecisionState.VERIFIED,
                final_answer       = draft.text,
                original_draft     = draft.text,
                trust_score        = trust_score,
                ttl_recommendation = self._ttl(query_result.fact_type, "full", query_result.relation_type),
                commit_type        = "full",
                evidence_used      = [best.original],
                evidence_highlights = self._highlights_from_evidence([best.original]),
            )

        # --- Special path C: Strong relation-supported evidence ---
        # Similarity alone is too brittle for:
        #   - concise correct drafts vs long evidence snippets
        #   - refusal drafts ("I don't know") followed by a strong verified answer
        relation_fast_path = (
            query_result.relation_type != "unknown"
            # Strong relation support should carry short factual answers like founders
            # even when snippet wording differs from the draft just enough to depress cosine similarity.
            and best.support_score >= max(
                min_support,
                CONFIG.decision.relation_supported_min_score,
            )
            and trust_score >= CONFIG.decision.update_min_trust
            and not evidence_set.has_contradictions
        )
        if relation_fast_path and self._draft_is_uncertainty_refusal(draft.text):
            logger.info(
                f"Decision: RELATION-SUPPORTED UPDATE  "
                f"relation={query_result.relation_type}  trust={trust_score:.3f}"
            )
            corrected = self._find_corrected_spans(draft.text, evidence_text)
            return DecisionResult(
                state              = DecisionState.UPDATED,
                final_answer       = rendered_answer,
                original_draft     = draft.text,
                trust_score        = trust_score,
                ttl_recommendation = self._ttl(query_result.fact_type, "full", query_result.relation_type),
                commit_type        = "full",
                corrected_spans    = corrected,
                evidence_used      = [best.original],
                evidence_highlights = self._highlights_from_evidence([best.original]),
            )
        # Use the precise short-answer containment check when it works, but
        # still allow relation-backed paraphrases like "CEO" vs "chief executive officer"
        # or founder snippets that omit the company name in the chosen sentence.
        _draft_supported = (
            self._is_short_supported_answer(draft.text, evidence_text)
            or self._content_token_coverage(draft.text, evidence_text) >= 0.60
        )
        if relation_fast_path and _draft_supported and not draft_negated_by_evidence:
            logger.info(
                f"Decision: RELATION-SUPPORTED VERIFIED  "
                f"relation={query_result.relation_type}  trust={trust_score:.3f}"
            )
            return DecisionResult(
                state              = DecisionState.VERIFIED,
                final_answer       = draft.text,
                original_draft     = draft.text,
                trust_score        = trust_score,
                ttl_recommendation = self._ttl(query_result.fact_type, "full", query_result.relation_type),
                commit_type        = "full",
                evidence_used      = [best.original],
                evidence_highlights = self._highlights_from_evidence([best.original]),
            )

        # --- Case 4: Conflicting evidence ---
        if evidence_set.has_contradictions and sim < CONFIG.decision.conflict_threshold:
            return self._conflicting(
                draft, evidence_text, trust_score, query_result,
                evidence_set.contradiction_summary,
                [best.original],
                evidence_highlights=[],
                conflict_highlights=self._highlights_from_processed(
                    evidence_set.top_contradictions(limit=2)
                ),
            )

        # --- Case 5: Draft matches evidence → VERIFIED ---
        if (
            sim >= CONFIG.decision.verified_similarity_threshold
            and not draft_negated_by_evidence
        ):
            return DecisionResult(
                state             = DecisionState.VERIFIED,
                final_answer      = draft.text,
                original_draft    = draft.text,
                trust_score       = trust_score,
                ttl_recommendation = self._ttl(query_result.fact_type, "full", query_result.relation_type),
                commit_type       = "full",
                evidence_used     = [best.original],
                evidence_highlights = self._highlights_from_evidence([best.original]),
            )

        # --- Case 6: Evidence differs significantly → UPDATED ---
        # Guard: only promote evidence as the final answer when it has at least
        # minimal similarity to the draft. A near-zero sim means the evidence is
        # a general article (e.g. country overview) answering a different question
        # than the draft (e.g. "Berlin") — promoting it would be wrong.
        if (
            trust_score >= CONFIG.decision.update_min_trust
            and sim >= CONFIG.decision.update_min_similarity
        ):
            corrected = self._find_corrected_spans(draft.text, evidence_text)
            return DecisionResult(
                state              = DecisionState.UPDATED,
                final_answer       = rendered_answer,
                original_draft     = draft.text,
                trust_score        = trust_score,
                ttl_recommendation = self._ttl(query_result.fact_type, "full", query_result.relation_type),
                commit_type        = "full",
                corrected_spans    = corrected,
                evidence_used      = [best.original],
                evidence_highlights = self._highlights_from_evidence([best.original]),
            )

        # --- Case 7: Evidence exists but trust/sim too low ---
        # If the draft itself is an uncertainty refusal ("I don't know"), showing
        # CONFLICTING is misleading — the issue is a weak draft, not a source conflict.
        if self._draft_is_uncertainty_refusal(draft.text) or self._draft_is_low_confidence(draft):
            return self._low_confidence(
                draft,
                "Draft is uncertain and evidence similarity is too low to auto-correct",
            )
        return self._conflicting(
            draft, evidence_text, trust_score, query_result,
            "Trust score below update threshold",
            [best.original],
            evidence_highlights=self._highlights_from_evidence([best.original]),
        )

    # ------------------------------------------------------------------
    # State constructors
    # ------------------------------------------------------------------

    def _speculative(self, draft: DraftAnswer, reason: str) -> DecisionResult:
        """Opinion / creative queries — shown as ≈ Speculative, not Unverified."""
        logger.info(f"Decision state: SPECULATIVE  reason={reason}")
        return DecisionResult(
            state              = DecisionState.SPECULATIVE,
            final_answer       = draft.text,
            original_draft     = draft.text,
            trust_score        = draft.sequence_confidence * 0.75,
            ttl_recommendation = 0,
            commit_type        = "none",
            warning_note       = reason,
        )

    def _unverified(self, draft: DraftAnswer, qr: QueryResult) -> DecisionResult:
        logger.info("Decision state: UNVERIFIED")
        return DecisionResult(
            state              = DecisionState.UNVERIFIED,
            final_answer       = draft.text,
            original_draft     = draft.text,
            trust_score        = draft.sequence_confidence * 0.7,
            ttl_recommendation = 0,
            commit_type        = "none",
        )

    def _unable_to_verify(self, draft: DraftAnswer, qr: QueryResult) -> DecisionResult:
        # Upgrade to STALE_UNVERIFIED when the draft is likely outdated.
        # Two triggers, both require: current_state query + no current indicators.
        # Trigger A: linguistic stale markers in draft ("former", "previous", etc.)
        # Trigger B: draft is a knowledge-cutoff admission ("as of my training…")
        #            — an LLM saying "I don't know after 2023" on a current_state
        #            query is semantically identical to "my answer may be stale".
        if (
            qr is not None
            and qr.verifiability == "current_state"
            and (
                self._has_stale_markers(draft.text)
                or self._draft_is_cutoff_admission(draft.text)
            )
            and not self._has_current_indicators(draft.text)
        ):
            return self._stale_unverified(draft, qr)
        logger.info("Decision state: UNABLE_TO_VERIFY")
        return DecisionResult(
            state              = DecisionState.UNABLE_TO_VERIFY,
            final_answer       = draft.text,
            original_draft     = draft.text,
            trust_score        = draft.sequence_confidence * 0.5,
            ttl_recommendation = 0,
            commit_type        = "none",
        )

    def _stale_unverified(self, draft: DraftAnswer, qr: QueryResult) -> DecisionResult:
        """
        Emitted when verification failed on a current_state query AND the draft
        contains stale linguistic markers (former, previous, replaced by…).
        The UI renders this as "⚠ Stale — unverified" rather than the generic
        "? Unable to verify", alerting the user that the answer is likely outdated.
        """
        logger.info(
            "Decision state: STALE_UNVERIFIED  "
            "reason=draft contains stale markers for a current_state query"
        )
        return DecisionResult(
            state              = DecisionState.STALE_UNVERIFIED,
            final_answer       = draft.text,
            original_draft     = draft.text,
            trust_score        = draft.sequence_confidence * 0.35,   # extra caution
            ttl_recommendation = 0,
            commit_type        = "none",
            warning_note       = (
                "This answer may be outdated — verification could not confirm the current state. "
                "The draft references previous or former information."
            ),
        )

    def _low_confidence(self, draft: DraftAnswer, reason: str) -> DecisionResult:
        logger.info(f"Decision state: LOW_CONFIDENCE  reason={reason}")
        calibrated = self._calibrated_draft_confidence(draft)
        return DecisionResult(
            state              = DecisionState.LOW_CONFIDENCE,
            final_answer       = draft.text,
            original_draft     = draft.text,
            # Clamp the trust score so low-confidence outputs are visibly cautious in the UI.
            trust_score        = min(calibrated * 0.6, 0.35),
            ttl_recommendation = 0,
            commit_type        = "none",
            warning_note       = reason,
        )

    def _conflicting(
        self,
        draft: DraftAnswer,
        evidence_text: str,
        trust_score: float,
        qr: Optional[QueryResult],
        reason: Optional[str],
        evidence_used: List[Evidence],
        evidence_highlights: Optional[List[EvidenceHighlight]] = None,
        conflict_highlights: Optional[List[EvidenceHighlight]] = None,
    ) -> DecisionResult:
        logger.info(f"Decision state: CONFLICTING  reason={reason}")
        return DecisionResult(
            state              = DecisionState.CONFLICTING,
            final_answer       = draft.text,  # keep draft but flag it
            original_draft     = draft.text,
            trust_score        = trust_score,
            ttl_recommendation = self._ttl(
                (qr.fact_type if qr else "unknown"),
                "provisional",
                (qr.relation_type if qr else ""),
            ),
            commit_type        = "provisional",
            conflict_reason    = reason,
            evidence_used      = evidence_used,
            evidence_highlights = evidence_highlights or self._highlights_from_evidence(evidence_used),
            conflict_highlights = conflict_highlights or [],
        )

    def _conflicting_only(
        self,
        draft: DraftAnswer,
        reason: str,
        evidence_set: ProcessedEvidenceSet,
    ) -> DecisionResult:
        strongest = evidence_set.strongest_contradicted
        # Keep trust conservative because no single source won the contradiction check.
        trust_score = min(strongest.composite_score if strongest else 0.40, 0.49)
        top_conflicts = evidence_set.top_contradictions(limit=2)
        evidence_used = [item.original for item in top_conflicts] if top_conflicts else ([strongest.original] if strongest else [])
        return self._conflicting(
            draft,
            strongest.original.evidence_text if strongest else draft.text,
            trust_score,
            None,
            reason,
            evidence_used,
            evidence_highlights=[],
            conflict_highlights=self._highlights_from_processed(top_conflicts),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_trust(
        self,
        agent_trust: float,
        evidence_conf: float,
        freshness: float,
    ) -> float:
        # Weight rationale:
        #   agent_trust   0.45 — adaptive store-backed; most meaningful signal
        #   freshness     0.30 — raised from 0.25; stale evidence is a primary failure mode
        #   evidence_conf 0.25 — raw confidence is mostly the agent's static base score;
        #                        lowered from 0.35 to reduce Wikipedia A=0.90 over-trust
        return min(1.0, 0.45 * agent_trust + 0.25 * evidence_conf + 0.30 * freshness)

    def _agent_trust(self, agent_id: str, source: str = "") -> float:
        base = {
            "A": CONFIG.agent.agent_a_trust,
            "B": CONFIG.agent.agent_b_trust,
            "C": CONFIG.agent.agent_c_trust,
        }.get(agent_id, 0.50)
        if not self._trust_store:
            return base
        # Blend learned agent history first, then let the concrete source refine it further.
        adapted = self._trust_store.effective_agent_trust(agent_id, base)
        return self._trust_store.effective_source_trust(source, adapted)

    def _calibrated_draft_confidence(self, draft: DraftAnswer) -> float:
        # Mirror post-gate calibration so decision-time downgrade uses the same confidence logic.
        entropy_penalty = min(draft.entropy_score / 5.0, 1.0)
        return draft.sequence_confidence * (1.0 - entropy_penalty * 0.5)

    def _draft_is_low_confidence(self, draft: DraftAnswer) -> bool:
        return (
            self._calibrated_draft_confidence(draft)
            < CONFIG.verification.post_gate_correction_threshold
        )

    def _semantic_similarity(self, text_a: str, text_b: str) -> float:
        """
        Prefer the shared embedding backend for semantic similarity.
        Fall back to lexical/entity overlap if embeddings are still on mock.
        """
        from utils.helpers import keyword_overlap_score
        import re

        if embedding_backend() == "mock":
            emb_sim = keyword_overlap_score(text_a, text_b)
        else:
            emb_sim = semantic_similarity(text_a[:240], text_b[:240])
        kw_sim   = keyword_overlap_score(text_a, text_b)

        # Entity overlap bonus: fraction of proper nouns shared
        proper_a = set(re.findall(r"\b[A-Z][a-z]{2,}\b", text_a))
        proper_b = set(re.findall(r"\b[A-Z][a-z]{2,}\b", text_b))
        if proper_a and proper_b:
            entity_overlap = len(proper_a & proper_b) / max(len(proper_a), len(proper_b))
        else:
            entity_overlap = 0.0

        if embedding_backend() == "mock":
            return 0.65 * kw_sim + 0.35 * entity_overlap
        return 0.60 * emb_sim + 0.20 * kw_sim + 0.20 * entity_overlap

    def _ttl(self, fact_type: str, commit_type: str, relation_type: str = "") -> int:
        return CACHE_FRESHNESS.ttl_for(
            fact_type=fact_type,
            relation_type=relation_type,
            commit_type=commit_type,
        )

    def _winner_margin(self, best, candidates) -> float:
        if not best:
            return 0.0
        ranked = sorted(candidates, key=lambda item: item.composite_score, reverse=True)
        if len(ranked) < 2:
            return 1.0
        return max(0.0, ranked[0].composite_score - ranked[1].composite_score)

    def _minimum_support_score(self, qr: QueryResult) -> float:
        relation = (qr.relation_type or "").lower()
        if relation == "unknown":
            return 0.0
        if relation in {"winner", "live_score", "news_update"} and qr.time_sensitive == "current":
            return 0.60
        if relation in {"org_leader", "org_founder", "org_finance_leader", "chief_minister", "capital", "inventor", "price_quote", "economic_indicator"}:
            return 0.45
        return 0.35

    def _requires_fresh_evidence(self, qr: QueryResult) -> bool:
        return qr.verifiability == "current_state" or qr.time_sensitive == "current"

    def _has_current_indicators(self, text: str) -> bool:
        text_lower = (text or "").lower()
        return bool(re.search(
            r"\b(current|currently|as of|today|now|present|live|latest|serves as|"
            r"has served as|incumbent|chief executive officer|is the ceo|is ceo|"
            r"is the president|is president|is the prime minister|is prime minister|"
            r"trading at|market close today)\b",
            text_lower,
        ))

    def _has_stale_markers(self, text: str) -> bool:
        text_lower = (text or "").lower()
        has_markers = bool(re.search(
            r"\b(former|previous|interim|acting|past|used to be|previously|"
            r"before|until|ago|yesterday|two days ago|last year|retired|replaced by)\b",
            text_lower,
        ))
        if has_markers:
            return True
        current_year = time.gmtime().tm_year
        years = [int(year) for year in re.findall(r"\b(19\d{2}|20\d{2})\b", text_lower)]
        return any(year <= current_year - 2 for year in years)

    def _draft_is_cutoff_admission(self, draft_text: str) -> bool:
        """
        Returns True when the draft explicitly admits it cannot answer a question
        because of a training knowledge cutoff.

        For current_state queries this is semantically equivalent to staleness:
        the model is saying "my information stops at [date]" — which means the
        answer it holds may be outdated. We surface this as STALE_UNVERIFIED
        rather than the generic UNABLE_TO_VERIFY so the user sees a meaningful
        warning ("⚠ Stale — unverified") instead of an opaque failure badge.
        """
        text = (draft_text or "").lower()
        # Direct cutoff / knowledge-boundary phrases
        _CUTOFF_PHRASES = (
            "knowledge cutoff", "knowledge cut-off", "cutoff date", "cut-off date",
            "last updated", "training data", "my training",
            "i was trained", "as of my knowledge", "as of my training",
            "i don't have information after", "i don't have access to real",
            "i cannot provide real-time", "i'm not able to provide current",
            "my information only goes", "data only up to",
            "i lack access to current", "i am unable to provide current",
            "i do not have access to the latest", "i don't have the latest",
        )
        if any(phrase in text for phrase in _CUTOFF_PHRASES):
            return True
        # "as of [year < current_year - 1]" — model anchors its answer to a past year
        current_year = time.gmtime().tm_year
        for m in re.finditer(r"\bas of (?:early |mid |late )?(\d{4})\b", text):
            if int(m.group(1)) < current_year - 1:
                return True
        # "my knowledge only extends to December 2023" type phrase
        for m in re.finditer(r"\b(?:extends?|extends? to|goes? up to|through)\s+(?:\w+\s+)?(\d{4})\b", text):
            if int(m.group(1)) < current_year - 1:
                return True
        return False

    def _freshness_multiplier(self, qr: QueryResult, evidence_text: str, freshness: float) -> float:
        if not self._requires_fresh_evidence(qr):
            return 1.0
        multiplier = 1.0
        has_current = self._has_current_indicators(evidence_text)
        has_stale = self._has_stale_markers(evidence_text)
        if freshness < CONFIG.decision.current_min_freshness_score:
            multiplier *= CONFIG.decision.current_stale_penalty_multiplier
        if has_stale and not has_current:
            multiplier *= CONFIG.decision.current_stale_penalty_multiplier
        elif has_current:
            multiplier = min(1.20, multiplier + CONFIG.decision.current_indicator_bonus)
        return multiplier

    def _freshness_penalty_reason(self, qr: QueryResult, evidence_text: str, freshness: float) -> str | None:
        if not self._requires_fresh_evidence(qr):
            return None
        reasons: List[str] = []
        has_current = self._has_current_indicators(evidence_text)
        has_stale = self._has_stale_markers(evidence_text)
        if freshness < CONFIG.decision.current_min_freshness_score:
            reasons.append(
                f"Current-state query requires fresher evidence (freshness={freshness:.2f})"
            )
        if has_stale and not has_current:
            reasons.append("Evidence text appears stale for a current-state query")
        return "; ".join(reasons) if reasons else None

    def _prefer_current_state_candidate(
        self,
        qr: QueryResult,
        best,
        candidates,
        min_support: float,
    ):
        """
        When current-state evidence exists, prefer the candidate that still looks
        current after snippet-level freshness checks rather than the one with the
        highest generic support score. This avoids current-role queries choosing
        timeline/leadership-history snippets over explicit "current CEO" snippets.
        """
        if not best or not self._requires_fresh_evidence(qr):
            return best

        viable = [item for item in candidates if item.support_score >= min_support]
        if not viable:
            return best

        def _score(item) -> tuple[int, int, float, float, float]:
            text = item.original.evidence_text
            has_current = self._has_current_indicators(text)
            stale_only = self._has_stale_markers(text) and not has_current
            return (
                int(not stale_only),
                int(has_current),
                item.freshness_score,
                item.support_score,
                item.composite_score,
            )

        preferred = max(viable, key=_score)
        return preferred if _score(preferred) > _score(best) else best

    def _find_corrected_spans(self, draft: str, evidence: str) -> List[str]:
        """
        Naive span detection: returns draft words that don't appear in evidence.
        Production: use a proper token-level diff.
        """
        draft_words    = set(draft.lower().split())
        evidence_words = set(evidence.lower().split())
        stop = {"the","a","an","is","are","was","of","in","on","at","to"}
        diff = (draft_words - evidence_words) - stop
        return sorted(diff)[:5]  # top 5 differing tokens

    def _draft_is_uncertainty_refusal(self, draft_text: str) -> bool:
        text = (draft_text or "").lower()
        return any(
            phrase in text
            for phrase in (
                "i don't know",
                "i dont know",
                "i don't have",
                "i dont have",
                "not aware",
                "unable to",
                "no information",
                "don't have information",
                "do not have information",
                "couldn't find",
                "could not find",
                "i'm not aware",
                "im not aware",
            )
        )

    def _content_token_coverage(self, draft_text: str, evidence_text: str) -> float:
        stop = {
            "the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "at", "to",
            "for", "and", "or", "who", "what", "when", "where", "why", "how", "current",
        }
        draft_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", (draft_text or "").lower())
            if token not in stop
        }
        if not draft_tokens:
            return 0.0
        evidence_lower = (evidence_text or "").lower()
        positive_hits = 0
        negated_hits = 0
        for token in draft_tokens:
            if token not in evidence_lower:
                continue
            if self._is_negated_in_context(token, evidence_lower):
                negated_hits += 1
            else:
                positive_hits += 1
        if negated_hits > 0 and not self._text_has_negation(draft_text):
            # A long draft should not verify if any key token is present only as
            # a negated mention in the evidence.
            return 0.0
        return positive_hits / len(draft_tokens)

    _NEGATION_PREFIXES = re.compile(
        r"\b(not|no|never|isn't|is not|wasn't|was not|aren't|are not|"
        r"don't|do not|doesn't|does not|didn't|did not|"
        r"incorrectly|mistakenly|contrary|instead of|rather than|"
        r"formerly|previously|used to be|replaced by|succeeded by)\b",
        re.IGNORECASE,
    )
    _NEGATION_SUFFIXES = re.compile(
        r"\b(?:is|are|was|were|be|been|being)\s+not\b(?!\s+only\b)|"
        r"\b(?:isn't|aren't|wasn't|weren't)\b|"
        r"\bno longer\b",
        re.IGNORECASE,
    )

    def _is_negated_in_context(self, term: str, evidence_lower: str) -> bool:
        """
        Return True if `term` appears in `evidence_lower` only inside a negation
        context (e.g. "not Sydney", "incorrectly called Paris").
        """
        idx = 0
        term_lower = term.lower()
        found = False
        while True:
            pos = evidence_lower.find(term_lower, idx)
            if pos < 0:
                break
            found = True
            # Look back up to 40 chars for a negation word
            prefix_window = evidence_lower[max(0, pos - 40): pos]
            suffix_window = evidence_lower[pos: pos + len(term_lower) + 40]
            negated_here = bool(
                self._NEGATION_PREFIXES.search(prefix_window)
                or self._NEGATION_SUFFIXES.search(suffix_window)
            )
            if not negated_here:
                return False   # found a non-negated occurrence — term IS supported
            idx = pos + 1
        return found   # True only if every found occurrence was negated

    def _is_short_supported_answer(self, draft_text: str, evidence_text: str) -> bool:
        draft_core = (draft_text or "").strip().rstrip(".").lower()
        evidence_lower = (evidence_text or "").lower()
        if not draft_core or len(draft_core) > 80:
            return False
        if draft_core in evidence_lower:
            # Guard against negation contexts like "not Sydney as many assume"
            if self._is_negated_in_context(draft_core, evidence_lower):
                return False
            return True

        draft_tokens = [
            token for token in re.findall(r"[a-z0-9]+", draft_core)
            if token not in {"the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "at", "to"}
        ]
        if not draft_tokens:
            return False
        if len(draft_tokens) == 1:
            tok = draft_tokens[0]
            return tok in evidence_lower and not self._is_negated_in_context(tok, evidence_lower)

        # Short factual answers like dates or founders often appear in a longer
        # supporting sentence with different word order, so require token coverage.
        # A token that only appears in a negation context ("not Sydney") does NOT count.
        hits = sum(
            1 for token in draft_tokens
            if token in evidence_lower
            and not self._is_negated_in_context(token, evidence_lower)
        )
        return hits == len(draft_tokens)

    def _text_has_negation(self, text: str) -> bool:
        return bool(self._NEGATION_PREFIXES.search((text or "").lower()))

    def _draft_contradicted_by_negation(self, draft_text: str, evidence_text: str) -> bool:
        """
        Return True if the evidence negates a key content token from a
        non-negated draft. This prevents token overlap from verifying drafts like
        "Sydney is the capital of Australia" against evidence such as
        "Canberra, not Sydney as many assume" or "Sydney is not the capital".
        """
        if self._text_has_negation(draft_text):
            # Drafts that already contain their own negation/contrast are too
            # ambiguous for this guard; let the normal evidence flow handle them.
            return False
        stop = {"the", "a", "an", "is", "are", "was", "were", "of", "in",
                "on", "at", "to", "and", "or", "its", "it", "be", "been"}
        draft_tokens = [
            t for t in re.findall(r"[a-z]+", (draft_text or "").lower())
            if len(t) > 2 and t not in stop
        ]
        if not draft_tokens:
            return False
        evidence_lower = (evidence_text or "").lower()
        return any(
            t in evidence_lower and self._is_negated_in_context(t, evidence_lower)
            for t in draft_tokens
        )

    def _highlights_from_processed(self, items) -> List[EvidenceHighlight]:
        return self._highlights_from_evidence([item.original for item in items])

    def _highlights_from_evidence(self, evidence_items: List[Evidence]) -> List[EvidenceHighlight]:
        highlights: List[EvidenceHighlight] = []
        seen: set[tuple[str, str]] = set()
        for item in evidence_items:
            snippet = item.evidence_text.strip() or extract_supporting_snippet(item.raw_text or item.evidence_text)  # Preserve the agent-selected support sentence instead of re-splitting a good snippet away.
            key = (item.source, snippet)
            if not snippet or key in seen:
                continue
            seen.add(key)
            highlights.append(EvidenceHighlight(
                source=item.source,
                snippet=snippet,
                agent_id=item.agent_id,
                confidence=item.confidence,
            ))
        return highlights
