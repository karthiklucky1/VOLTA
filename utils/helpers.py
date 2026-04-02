"""
Pure utility functions — no imports from other VOLTA modules.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass
from typing import Iterable, List


# ---------------------------------------------------------------------------
# Embeddings (mock)
# ---------------------------------------------------------------------------

def mock_embedding(text: str, dim: int = 64) -> List[float]:
    """
    Deterministic mock embedding using a seeded RNG derived from the text hash.
    Same text → same embedding; different text → different embedding.
    Real system would call a sentence-transformer model here.
    """
    seed = int(hashlib.md5(text.lower().encode()).hexdigest(), 16) % (2 ** 31)
    rng = random.Random(seed)
    raw = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


# ---------------------------------------------------------------------------
# Vector maths
# ---------------------------------------------------------------------------

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two pre-normalised or raw vectors."""
    if len(a) != len(b):
        raise ValueError(f"Dimension mismatch: {len(a)} vs {len(b)}")
    dot  = sum(x * y for x, y in zip(a, b))
    na   = math.sqrt(sum(x * x for x in a))
    nb   = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


# ---------------------------------------------------------------------------
# Probability maths
# ---------------------------------------------------------------------------

def geometric_mean(probs: List[float]) -> float:
    """
    Geometric mean of a list of probabilities.
    Used for sequence-level confidence from token log-probs.
    """
    if not probs:
        return 0.0
    log_sum = sum(math.log(max(p, 1e-10)) for p in probs)
    return math.exp(log_sum / len(probs))


def token_entropy(probs: List[float]) -> float:
    """
    Average token entropy over a sequence.
    High entropy → the model is uncertain across many tokens.
    Each per-token entropy = -p * log2(p)  ... simplified here to use
    the token probability directly as a stand-in for the top-1 prob.
    """
    if not probs:
        return 0.0
    entropies = [-p * math.log2(max(p, 1e-10)) for p in probs]
    return sum(entropies) / len(entropies)


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def normalise_query(text: str) -> str:
    """Lowercase, strip punctuation at edges, collapse whitespace."""
    import re
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[?.!]+$", "", text).strip()
    return text


def keyword_overlap_score(a: str, b: str) -> float:
    """
    Simple keyword Jaccard overlap — used as a lightweight cross-encoder
    reranking signal when a real cross-encoder is unavailable.
    """
    stop = {"the", "a", "an", "is", "are", "was", "were", "of", "in",
            "on", "at", "to", "for", "and", "or", "what", "who", "how"}
    words_a = set(a.lower().split()) - stop
    words_b = set(b.lower().split()) - stop
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union        = words_a | words_b
    return len(intersection) / len(union)


_SNIPPET_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "at", "to",
    "for", "and", "or", "what", "who", "how", "why", "when", "where", "which",
    "current", "latest", "today", "tell", "me", "about", "right",
}

_FACT_RELATION_HINTS = {
    "market": {"stock", "share", "price", "trading", "market"},
    "sports_live": {"score", "won", "match", "defeated", "league"},
    "news_live": {"today", "latest", "reported", "news"},
    "historical": {"capital", "founded", "born", "died", "first", "won"},
    "political": {"president", "prime minister", "ceo", "leader"},
    "scientific": {"boiling", "melting", "formula", "compound", "element", "degrees", "temperature"},
}

_RELATION_HINTS = {
    "org_leader": {"ceo", "chief executive", "executive officer", "chairman", "leadership", "lead", "leads", "run", "runs", "heads", "in charge"},
    "org_finance_leader": {"cfo", "chief financial officer", "finance chief"},
    "chief_minister": {"chief minister", "cm", "government"},
    "org_founder": {"founder", "founded", "co-founded", "started", "established", "created", "launched"},
    "capital": {"capital", "city"},
    "winner": {"won", "winner", "defeated", "beat", "champion"},
    "price_quote": {"price", "trading", "quote", "$"},
    "live_score": {"score", "scorecard", "innings", "overs"},
    "inventor": {"invented", "inventor"},
    "news_update": {"latest", "reported", "headline", "news"},
    "sci_boiling_point": {"boiling point", "boils at", "boiling temperature", "vaporization", "evaporation"},
    "sci_melting_point": {"melting point", "melts at", "melting temperature", "freezing point", "fusion"},
    "sci_formula": {"formula", "chemical formula", "molecular formula", "composition", "molecule", "compound"},
    "sci_atomic_property": {"atomic number", "atomic mass", "atomic weight", "molecular weight", "molar mass"},
    "sci_physical_constant": {"speed of light", "planck", "gravitational constant", "avogadro"},
    "demographic_population": {"population", "inhabitants", "residents", "people"},
}


@dataclass(frozen=True)
class SupportScoreBreakdown:
    sentence: str
    query_hits: int
    entity_hits: int
    relation_hits: int
    answer_bonus: float
    draft_bonus: float
    relation_adjustment: float
    intro_penalty: float
    entity_only_penalty: float
    short_sentence_penalty: float
    position_penalty: float
    raw_score: float
    support_score: float

_NON_PERSON_NAME_PARTS = {
    "corporation", "company", "inc", "ltd", "llc", "league", "university",
    "college", "institute", "government", "ministry", "association",
    "technologies", "technology", "systems", "group", "state", "city",
    "county", "province", "department", "authority",
}


def _content_terms(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9']+", (text or "").lower())
    return [word for word in words if len(word) > 2 and word not in _SNIPPET_STOPWORDS]


def _split_sentences(text: str) -> List[str]:
    clean = " ".join((text or "").split())
    if not clean:
        return []
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", clean)
        if sentence.strip()
    ]


def _relation_terms(query: str, fact_type: str, relation_type: str = "") -> set[str]:
    query_lower = (query or "").lower()
    relation_key = (relation_type or "").lower()
    relation_terms = set(_RELATION_HINTS.get(relation_key, set()))
    if relation_key in {"", "unknown", "price_quote", "live_score", "news_update"}:
        # Once the relation is known, rank for the relation itself instead of the broad domain.
        relation_terms.update(_FACT_RELATION_HINTS.get((fact_type or "").lower(), set()))
    phrase_hints = {
        "capital": {"capital", "city"},
        "ceo": {"ceo", "chief executive", "executive officer"},
        "founded": {"founded", "founder", "co-founded", "established"},
        "first person": {"first person", "walk on the moon", "walked on the moon", "moon"},
        "born": {"born"},
        "won": {"won", "defeated", "beat"},
    }
    for key, hints in phrase_hints.items():
        if key in query_lower:
            relation_terms.update(hints)
    return relation_terms


def _has_person_name(sentence: str) -> bool:
    for first, second in re.findall(r"\b([A-Z][a-z]+) ([A-Z][a-z]+)\b", sentence):
        if first.lower() in _NON_PERSON_NAME_PARTS or second.lower() in _NON_PERSON_NAME_PARTS:
            continue
        return True
    return False


def _answer_type_bonus(sentence: str, answer_type: str, relation_type: str = "") -> float:
    if not answer_type or answer_type == "unknown":
        return 0.0

    if answer_type == "person":
        if _has_person_name(sentence):
            return 2.4
        return 0.0

    if answer_type == "date":
        if re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b", sentence, re.IGNORECASE):
            return 2.2
        if re.search(r"\b\d{4}\b", sentence):
            return 1.8
        return 0.0

    if answer_type == "number":
        if re.search(r"\$\d|\b\d[\d,]*(?:\.\d+)?\b", sentence):
            return 1.8
        return 0.0

    if answer_type in {"place", "city"}:
        if re.search(r"\bcapital\b|\bcity\b", sentence, re.IGNORECASE):
            return 1.6
        return 0.0

    if answer_type == "team":
        if _has_team_name(sentence):
            return 1.8
        if re.search(r"\b(?:the\s+)?[A-Z][a-z]{3,}(?:s|ers|ics|sox)\b", sentence):
            return 0.9
        return 0.0

    if answer_type == "measurement":
        # Structural: sentence contains a number adjacent to a unit or temperature word
        if re.search(
            r"\b\d+(?:\.\d+)?\s*(?:°\s?[CFK]|degrees?\s+(?:celsius|fahrenheit|kelvin)|"
            r"m/s|km/s|g/mol|kg/mol|Pa|kPa|bar|atm|eV|nm|amu|dalton)\b",
            sentence, re.IGNORECASE,
        ):
            return 2.0
        if re.search(r"\b\d+(?:\.\d+)?\b", sentence):
            return 1.0
        return 0.0

    if answer_type == "formula":
        # Structural: sentence contains a chemical formula pattern (H2O, CO2, NaCl)
        if re.search(r"\b[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)+\b", sentence):
            return 2.2
        return 0.0

    return 0.0


def _count_term_hits(sentence_lower: str, terms: Iterable[str], cap: int) -> int:
    hits = sum(1 for term in terms if term and term in sentence_lower)
    return min(cap, hits)


def _has_team_name(sentence: str) -> bool:
    """
    Returns True if the sentence contains something that looks like a sports
    team or club name without relying on a league-by-league keyword list.
    """
    if re.search(r"\b[A-Z]{2,5}\b", sentence):
        return True  # Team abbreviations like RCB, PSG, KKR.
    if re.search(r"\b(?:the\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b", sentence):
        return True  # Multi-word teams like Red Sox, Golden State Warriors.
    if re.search(
        r"\b(?:the\s+)?[A-Z][a-z]{3,}(?:s|ers|ics|sox|heat|jazz|thunder|city|united|rovers|rangers|sporting|athletic)\b",
        sentence,
    ):
        return True
    return False


def _has_temporal_cue(sentence_lower: str) -> bool:
    return bool(
        re.search(
            r"\b(today|yesterday|last|latest|recent|recently|current|this season|this match|matchday)\b",
            sentence_lower,
        )
        or re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b", sentence_lower)
        or re.search(r"\b20\d{2}\b", sentence_lower)
    )


def _relation_specific_adjustment(
    sentence: str,
    sentence_lower: str,
    query_terms: set[str],
    relation_type: str,
    relation_hits: int,
    answer_bonus: float,
    time_sensitive: str = "",
) -> float:
    bonus = 0.0
    relation_type = (relation_type or "").lower()
    needs_recency = bool({"last", "latest", "recent", "current", "today", "yesterday"} & query_terms)
    time_sensitive = (time_sensitive or "").lower()

    if relation_type in {"org_leader", "org_finance_leader", "chief_minister"}:
        if relation_hits > 0 and _has_person_name(sentence):
            bonus += 2.2
        elif relation_hits > 0:
            bonus += 0.6
        else:
            # Person names alone are not enough for role-holder queries.
            bonus -= 2.4
        if time_sensitive == "current":
            has_current_cue = bool(
                re.search(r"\b(current|now|today|serves as|is the ceo|chief executive officer|chairman|leads|runs|heads)\b", sentence_lower)
            )
            has_historic_cue = bool(
                re.search(r"\b(former|previous|replaced|succeeded|was ceo|in 19\d{2}|in 20\d{2})\b", sentence_lower)
            )
            if has_historic_cue and not has_current_cue:
                # Current role-holder queries should not prefer historic leadership sentences.
                bonus -= 5.8

    elif relation_type == "org_founder":
        if relation_hits > 0 and _has_person_name(sentence):
            bonus += 2.0
        elif relation_hits > 0:
            bonus += 0.5
        else:
            bonus -= 2.0

    elif relation_type == "capital":
        # Fire when the sentence directly states "capital of X is Y" or "X is the capital"
        capital_pattern = bool(re.search(
            r"\b(?:capital(?: city)? of\b|is the capital(?: city)?)\b",
            sentence_lower,
        ))
        if capital_pattern and answer_bonus > 0.0:
            bonus += 2.2   # raised from 1.6 — direct capital-of pattern is authoritative
        elif "capital" in sentence_lower and answer_bonus > 0.0:
            bonus += 1.4
        elif answer_bonus == 0.0 and "capital" not in sentence_lower:
            bonus -= 1.0

    elif relation_type == "winner":
        has_result_verb = bool(re.search(r"\b(won|beat|defeated)\b", sentence_lower))
        if has_result_verb and (_has_team_name(sentence) or _has_temporal_cue(sentence_lower)):
            bonus += 2.4
        elif "champion" in sentence_lower or "winners list" in sentence_lower:
            bonus -= 1.2
        if needs_recency and not (has_result_verb and _has_temporal_cue(sentence_lower)):
            # Current-result queries need an actual result cue, not a generic league overview.
            bonus -= 1.8

    elif relation_type == "price_quote":
        if relation_hits > 0 and answer_bonus > 0.0:
            bonus += 2.0
        elif answer_bonus == 0.0:
            bonus -= 1.4

    elif relation_type == "inventor":
        if relation_hits > 0 and _has_person_name(sentence):
            bonus += 1.8
        elif relation_hits == 0:
            bonus -= 1.1

    elif relation_type == "news_update":
        if _has_temporal_cue(sentence_lower):
            bonus += 1.2

    elif relation_type == "demographic_population":
        # Strongly reward sentences that explicitly state a population figure.
        # "As of 2023, the population of Tokyo is approximately 13.96 million"
        # must outrank the intro "Tokyo is the capital and most populous city of Japan."
        has_pop_kw = bool(re.search(r"\b(?:population|inhabitants|residents|people)\b", sentence_lower))
        has_rich_number = bool(re.search(
            r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|trillion)\b",
            sentence_lower,
            re.IGNORECASE,
        ))
        has_plain_number = bool(re.search(
            r"\b\d{1,3}(?:,\d{3})+\b",   # e.g. 13,960,000 or 37,435,191
            sentence_lower,
        ))
        has_any_number = has_rich_number or has_plain_number
        if has_pop_kw and has_any_number:
            bonus += 3.0   # direct population figure: population keyword + number present
            if has_rich_number:
                bonus += 0.8   # "X million" form is the canonical answer shape
        elif has_pop_kw and not has_any_number:
            # "population density" or "population growth" without an actual count
            bonus -= 0.5
        elif has_any_number and not has_pop_kw:
            # Random year, area figure, or ranking number — not a population sentence
            bonus -= 0.3
        else:
            # No number, no population keyword — introductory description sentence
            bonus -= 1.5

    return bonus


def _support_sentence_score(
    sentence: str,
    index: int,
    query_terms: set[str],
    entity_terms: list[str],
    relation_terms: set[str],
    relation_type: str,
    answer_type: str,
    draft_core: str,
    time_sensitive: str = "",
) -> float:
    return _support_sentence_breakdown(
        sentence,
        index,
        query_terms,
        entity_terms,
        relation_terms,
        relation_type,
        answer_type,
        draft_core,
        time_sensitive,
    ).raw_score


def _support_sentence_breakdown(
    sentence: str,
    index: int,
    query_terms: set[str],
    entity_terms: list[str],
    relation_terms: set[str],
    relation_type: str,
    answer_type: str,
    draft_core: str,
    time_sensitive: str = "",
) -> SupportScoreBreakdown:
    sentence_lower = sentence.lower()
    query_hits = _count_term_hits(sentence_lower, query_terms, cap=3)
    entity_hits = _count_term_hits(sentence_lower, entity_terms, cap=1)
    relation_hits = _count_term_hits(sentence_lower, relation_terms, cap=2)
    answer_bonus = _answer_type_bonus(sentence, answer_type, relation_type)
    draft_bonus = 2.0 if draft_core and draft_core in sentence_lower else 0.0
    intro_penalty = 0.0
    if (
        index == 0
        and relation_type in {"org_leader", "org_founder", "org_finance_leader", "chief_minister"}
        and relation_hits == 0
        and answer_bonus == 0.0
    ):
        # Intro sentences usually describe the organisation/entity, not the role-holder.
        intro_penalty = 2.7
    elif (
        index == 0
        and relation_type == "demographic_population"
        and not re.search(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b", sentence_lower)
    ):
        # The first sentence of a Wikipedia article ("Tokyo is the capital of Japan…")
        # typically introduces the place without stating the population figure.
        # Penalise it so the actual population-stating sentence scores higher.
        intro_penalty = 2.5
    relation_adjustment = _relation_specific_adjustment(
        sentence,
        sentence_lower,
        query_terms,
        relation_type,
        relation_hits,
        answer_bonus,
        time_sensitive,
    )
    position_penalty = 0.03 * index
    entity_only_penalty = 0.0

    score = (
        1.5 * query_hits
        + 1.0 * entity_hits
        + 2.6 * relation_hits
        + answer_bonus
        + draft_bonus
        + relation_adjustment
        - intro_penalty
        - position_penalty
    )
    if (
        relation_type in {"org_leader", "org_founder", "org_finance_leader", "chief_minister"}
        and entity_hits > 0
        and relation_hits == 0
        and answer_bonus == 0.0
    ):
        # Sentences that only restate the subject entity should not outrank the actual answer sentence.
        entity_only_penalty = 1.5
        score -= entity_only_penalty
    short_sentence_penalty = 0.0
    if len(sentence) < 15:
        short_sentence_penalty = 0.5
        score -= short_sentence_penalty

    return SupportScoreBreakdown(
        sentence=sentence,
        query_hits=query_hits,
        entity_hits=entity_hits,
        relation_hits=relation_hits,
        answer_bonus=answer_bonus,
        draft_bonus=draft_bonus,
        relation_adjustment=relation_adjustment,
        intro_penalty=intro_penalty,
        entity_only_penalty=entity_only_penalty,
        short_sentence_penalty=short_sentence_penalty,
        position_penalty=position_penalty,
        raw_score=score,
        support_score=0.0,  # filled after normalisation once the best sentence is known
    )


def support_signal_score(
    raw_text: str,
    query: str = "",
    entities: List[str] | None = None,
    fact_type: str = "",
    relation_type: str = "",
    answer_type: str = "",
    draft_hint: str = "",
    time_sensitive: str = "",
) -> float:
    return support_signal_breakdown(
        raw_text=raw_text,
        query=query,
        entities=entities,
        fact_type=fact_type,
        relation_type=relation_type,
        answer_type=answer_type,
        draft_hint=draft_hint,
        time_sensitive=time_sensitive,
    ).support_score


def support_signal_breakdown(
    raw_text: str,
    query: str = "",
    entities: List[str] | None = None,
    fact_type: str = "",
    relation_type: str = "",
    answer_type: str = "",
    draft_hint: str = "",
    time_sensitive: str = "",
) -> SupportScoreBreakdown:
    """
    Estimate how directly a piece of evidence supports the normalized query.
    Used by ranking so generic entity mentions do not outrank actual answers.
    """
    clean = " ".join((raw_text or "").split())
    if not clean:
        return SupportScoreBreakdown(
            sentence="",
            query_hits=0,
            entity_hits=0,
            relation_hits=0,
            answer_bonus=0.0,
            draft_bonus=0.0,
            relation_adjustment=0.0,
            intro_penalty=0.0,
            entity_only_penalty=0.0,
            short_sentence_penalty=0.0,
            position_penalty=0.0,
            raw_score=0.0,
            support_score=0.0,
        )

    sentences = _split_sentences(clean)
    if not sentences:
        sentences = [clean]

    query_terms = set(_content_terms(query))
    entity_terms = [entity.strip().lower() for entity in (entities or []) if entity.strip()]
    relation_terms = _relation_terms(query, fact_type, relation_type)
    draft_core = normalise_query(draft_hint) if draft_hint else ""

    best_breakdown = max(
        (
            _support_sentence_breakdown(
            sentence,
            index,
            query_terms,
            entity_terms,
            relation_terms,
            relation_type,
            answer_type,
            draft_core,
            time_sensitive,
        )
            for index, sentence in enumerate(sentences)
        ),
        key=lambda item: item.raw_score,
    )
    # Normalise to 0..1.
    # Theoretical max of _support_sentence_score:
    #   1.5×3 (query) + 1.0×1 (entity) + 2.6×2 (relation) + 2.4 (answer bonus)
    #   + 2.0 (draft bonus) + 2.4 (relation adjustment) ≈ 17.5
    # The old divisor of 8.0 was too low: anything scoring ≥ 8 clamped to 1.0,
    # collapsing the ranking signal for medium-high quality evidence.
    # 14.0 covers the realistic peak while still leaving headroom.
    _SUPPORT_SCORE_NORMALISER = 14.0
    support_score = max(0.0, min(1.0, best_breakdown.raw_score / _SUPPORT_SCORE_NORMALISER))
    return SupportScoreBreakdown(
        sentence=best_breakdown.sentence,
        query_hits=best_breakdown.query_hits,
        entity_hits=best_breakdown.entity_hits,
        relation_hits=best_breakdown.relation_hits,
        answer_bonus=best_breakdown.answer_bonus,
        draft_bonus=best_breakdown.draft_bonus,
        relation_adjustment=best_breakdown.relation_adjustment,
        intro_penalty=best_breakdown.intro_penalty,
        entity_only_penalty=best_breakdown.entity_only_penalty,
        short_sentence_penalty=best_breakdown.short_sentence_penalty,
        position_penalty=best_breakdown.position_penalty,
        raw_score=best_breakdown.raw_score,
        support_score=support_score,
    )


def _truncate_around_terms(text: str, terms: Iterable[str], limit: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean

    lower = clean.lower()
    first_match = min(
        (lower.find(term.lower()) for term in terms if term and lower.find(term.lower()) >= 0),
        default=-1,
    )
    if first_match < 0:
        return clean[: max(0, limit - 3)].rstrip() + "..."

    start = max(0, first_match - limit // 3)
    end = min(len(clean), start + limit)
    if end - start < limit:
        start = max(0, end - limit)

    if start > 0:
        prior_space = clean.rfind(" ", 0, start)
        if prior_space != -1:
            start = prior_space + 1
    if end < len(clean):
        next_space = clean.find(" ", end)
        if next_space != -1:
            end = next_space

    snippet = clean[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(clean):
        snippet = snippet + "..."
    return snippet


def select_supporting_snippet(
    raw_text: str,
    query: str = "",
    entities: List[str] | None = None,
    fact_type: str = "",
    relation_type: str = "",
    answer_type: str = "",
    draft_hint: str = "",
    time_sensitive: str = "",
    limit: int = 220,
) -> str:
    """
    Pick the sentence most likely to support the queried claim.
    Falls back to the first sentence-like span if nothing scores above zero.
    """
    clean = " ".join((raw_text or "").split())
    if not clean:
        return ""

    sentences = _split_sentences(clean)
    if not sentences:
        return _truncate_around_terms(clean, [], limit)

    query_terms = set(_content_terms(query))
    entity_terms = [entity.strip().lower() for entity in (entities or []) if entity.strip()]
    relation_terms = _relation_terms(query, fact_type, relation_type)
    draft_core = normalise_query(draft_hint) if draft_hint else ""

    ranked: list[tuple[float, int, str]] = []
    for index, sentence in enumerate(sentences):
        score = _support_sentence_score(
            sentence,
            index,
            query_terms,
            entity_terms,
            relation_terms,
            relation_type,
            answer_type,
            draft_core,
            time_sensitive,
        )
        ranked.append((score, index, sentence))

    best_score, _, best_sentence = max(ranked, key=lambda item: (item[0], -item[1], -len(item[2])))
    if best_score <= 0:
        for sentence in sentences:
            if len(sentence) >= 20:
                return _truncate_around_terms(sentence, query_terms or relation_terms, limit)
        return _truncate_around_terms(clean, query_terms or relation_terms, limit)

    focus_terms = set(query_terms) | relation_terms | {entity for entity in entity_terms if entity}
    if draft_core:
        focus_terms.add(draft_core)
    return _truncate_around_terms(best_sentence, focus_terms, limit)


def extract_supporting_snippet(text: str, limit: int = 160) -> str:
    """
    Extract a short evidence snippet for UI display.
    Prefers the first sentence-like span, then falls back to truncation.
    """
    clean = " ".join((text or "").split())
    if not clean:
        return ""

    sentences = _split_sentences(clean)
    for sentence in sentences:
        if 20 <= len(sentence) <= limit:
            return sentence
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 3)].rstrip() + "..."
