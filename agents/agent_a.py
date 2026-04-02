"""
Agent A — Wikipedia (Live)
───────────────────────────
Queries the Wikipedia REST API for authoritative evidence.

Strategy:
  1. For each entity extracted by QueryUnderstanding, try a direct
     Wikipedia page lookup (REST v1 summary endpoint).
  2. If that misses, fall back to the OpenSearch API to find the
     best matching article.
  3. Returns up to 3 evidence items, scored by entity overlap.

Trust score: 0.90  (Wikipedia is high-quality but can be imprecise)
"""

from __future__ import annotations

import asyncio
import re
from typing import List

from utils.helpers import select_supporting_snippet
from utils.models import Evidence, QueryResult
from utils.http import request_with_retries
from utils.metrics import OBSERVABILITY
from utils.logging import get_logger
from .base import BaseAgent

_module_log = get_logger("volta.agents.agent_a")
_HEADERS    = {"User-Agent": "VOLTA/1.0 (research project)"}
_TIMEOUT    = 3   # seconds per HTTP call (must stay under per_agent_timeout_seconds)
_MAX_ITEMS  = 3

# ---------------------------------------------------------------------------
# Context signals → Wikipedia disambiguation suffix
# When a query contains these keywords, prepend a suffix to the entity so
# Wikipedia resolves it to the right article instead of the most popular one.
# Each entry: (keyword_set, suffix_to_append_to_entity)
# Checked in order — first match wins.
# ---------------------------------------------------------------------------
_CONTEXT_HINTS = [
    # Finance / company
    ({"stock", "share", "price", "market", "nasdaq", "nyse", "ipo",
      "revenue", "profit", "earnings", "ceo", "founder", "founded",
      "created", "launched", "company", "startup", "valuation", "fund"}, "company"),
    # Food / nutrition
    ({"fruit", "vegetable", "recipe", "eat", "calorie", "nutrition",
      "vitamin", "food", "diet", "cook", "bake", "grow", "tree", "plant",
      "seed", "taste", "flavor"}, "fruit"),
    # Geography / place
    ({"river", "country", "city", "capital", "mountain", "lake",
      "continent", "geography", "map", "region", "state", "province"}, "geography"),
    # Chemical element
    ({"element", "atom", "atomic", "periodic", "chemical", "molecule",
      "compound", "metal", "gas", "liquid"}, "element"),
    # Sports team / club
    ({"team", "club", "league", "championship", "match", "score",
      "cricket", "football", "soccer", "basketball", "baseball"}, "sports team"),
]


def _candidate_titles(entity: str, query_result: QueryResult) -> list[str]:
    """
    Return an ordered list of Wikipedia titles to try for this entity.
    Most specific (with context suffix) is tried first.
    Falls back to plain entity if no context match.
    """
    q_lower = (query_result.canonical_query or "").lower()
    ft      = (query_result.fact_type or "").lower()
    relation = (query_result.relation_type or "").lower()

    # Fact-type gives us a strong prior even without keyword matches
    ft_hint = None
    if ft in ("market",):
        ft_hint = "company"
    elif ft in ("sports_live", "sports"):
        ft_hint = "sports team"
    elif relation in {"org_leader", "org_finance_leader", "org_founder"}:
        # Relation-aware disambiguation fixes cases like "Who founded Amazon?"
        # where the query is historical, not market, but the entity is still a company.
        ft_hint = "company"
    elif relation in {"winner", "live_score"}:
        ft_hint = "sports team"
    elif relation == "capital":
        ft_hint = "geography"

    # head_of_state: search for the role article directly ("Prime Minister of India")
    # This prevents the entity "India" from resolving to the India country article
    # instead of the correct role-holder article.
    if relation == "head_of_state":
        if "prime minister" in q_lower or " pm of " in q_lower or q_lower.endswith(" pm"):
            return [
                f"Prime Minister of {entity}",
                f"{entity} prime minister",
                entity,
            ]
        if "president" in q_lower:
            return [
                f"President of {entity}",
                f"{entity} president",
                entity,
            ]
        if "chancellor" in q_lower:
            return [f"Chancellor of {entity}", entity]
        # Fallback: try both PM and President titles
        return [
            f"Prime Minister of {entity}",
            f"President of {entity}",
            entity,
        ]

    for keywords, suffix in _CONTEXT_HINTS:
        if ft_hint == suffix or any(kw in q_lower for kw in keywords):
            # Try "<Entity> (<suffix>)" first (Wikipedia disambig format)
            # then "<Entity> <suffix>", then plain entity
            return [
                f"{entity} ({suffix})",
                f"{entity} {suffix}",
                entity,
            ]

    return [entity]


def _direct_lookup(title: str, request_logger=None) -> dict | None:
    """
    Try Wikipedia REST summary for a title.
    Returns JSON or None. Skips disambiguation pages.
    """
    slug = title.replace(" ", "_")
    try:
        r = request_with_retries(
            "GET",
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            request_name="Wikipedia summary",
            headers=_HEADERS,
            timeout=_TIMEOUT,
            request_logger=request_logger,
        )
        if r.status_code == 200:
            data = r.json()
            # Skip disambiguation pages — they have no useful extract
            if data.get("type") == "disambiguation":
                OBSERVABILITY.incr("agent_a.wikipedia.disambiguation", title=title)
                return None
            return data
        OBSERVABILITY.incr(
            "agent_a.wikipedia.http_error",
            title=title,
            status=str(r.status_code),
        )
    except Exception as exc:
        OBSERVABILITY.incr(
            "agent_a.wikipedia.exception",
            title=title,
            kind=type(exc).__name__,
        )
        log_ref = request_logger or _module_log
        log_ref.warning(
            f"  Agent A _direct_lookup failed  title={title!r}  "
            f"error={type(exc).__name__}: {exc}"
        )
    return None


def _search_lookup(query: str, request_logger=None, limit: int = 2) -> list[dict]:
    """OpenSearch fallback — returns list of page dicts."""
    try:
        r = request_with_retries(
            "GET",
            "https://en.wikipedia.org/w/api.php",
            request_name="Wikipedia opensearch",
            params={
                "action": "opensearch",
                "search": query,
                "limit": limit,
                "format": "json",
            },
            headers=_HEADERS,
            timeout=_TIMEOUT,
            request_logger=request_logger,
        )
        if r.status_code != 200:
            OBSERVABILITY.incr(
                "agent_a.opensearch.http_error",
                query=query[:60],
                status=str(r.status_code),
            )
            return []
        _, titles, _, urls = r.json()
        results = []
        for title, _ in zip(titles, urls):
            page = _direct_lookup(title, request_logger=request_logger)
            if page:
                results.append(page)
        return results
    except Exception as exc:
        OBSERVABILITY.incr(
            "agent_a.opensearch.exception",
            query=query[:60],
            kind=type(exc).__name__,
        )
        log_ref = request_logger or _module_log
        log_ref.warning(
            f"  Agent A _search_lookup failed  query={query!r}  "
            f"error={type(exc).__name__}: {exc}"
        )
        return []


def _page_extract_lookup(title: str, request_logger=None) -> str:
    """
    Fetch a richer plaintext intro than the REST summary provides.
    This lets us choose a claim-bearing sentence instead of relying on
    the generic lead line alone.
    """
    try:
        r = request_with_retries(
            "GET",
            "https://en.wikipedia.org/w/api.php",
            request_name="Wikipedia extracts",
            params={
                "action": "query",
                "prop": "extracts",
                "titles": title,
                "explaintext": 1,
                "exintro": 1,
                "redirects": 1,
                "format": "json",
                "formatversion": 2,
            },
            headers=_HEADERS,
            timeout=_TIMEOUT,
            request_logger=request_logger,
        )
        if r.status_code != 200:
            OBSERVABILITY.incr(
                "agent_a.extracts.http_error",
                title=title,
                status=str(r.status_code),
            )
            return ""
        pages = r.json().get("query", {}).get("pages", [])
        if not pages:
            return ""
        return (pages[0].get("extract") or "").strip()
    except Exception as exc:
        OBSERVABILITY.incr(
            "agent_a.extracts.exception",
            title=title,
            kind=type(exc).__name__,
        )
        log_ref = request_logger or _module_log
        log_ref.warning(
            f"  Agent A _page_extract_lookup failed  title={title!r}  "
            f"error={type(exc).__name__}: {exc}"
        )
        return ""


# ---------------------------------------------------------------------------
# Adversarial query generator
# Inverts the original query to find counter-evidence (the "bear case").
# Domain-aware rules — no LLM call needed, deterministic and free.
# ---------------------------------------------------------------------------

# Maps domain → adversarial suffix phrases to append to the search
_ADVERSARIAL_SUFFIXES: dict[str, list[str]] = {
    "finance":  ["risks",        "analyst downgrade",  "bearish outlook",
                 "criticism",    "problems",           "controversy"],
    "health":   ["risks",        "side effects",       "dangers",
                 "contraindications", "warnings",      "adverse effects"],
    "general":  ["criticism",    "controversy",        "problems",
                 "opposing view","disputed",           "issues"],
    "news":     ["criticism",    "disputed",           "opposing view",
                 "controversy",  "bias",               "fact check"],
    "politics": ["criticism",    "opposition",         "controversy",
                 "disputed",     "opposing view",      "backlash"],
    "sports":   ["injury",       "suspension",         "losing streak",
                 "controversy",  "criticism"],
    "tech":     ["criticism",    "problems",           "controversy",
                 "security flaw","limitations",        "failure"],
    "coding":   ["pitfalls",     "common mistakes",    "limitations",
                 "anti-patterns","drawbacks"],
    "science":  ["criticism",    "disputed",           "replication crisis",
                 "controversy",  "opposing study"],
}

# Legitimacy queries get a special adversarial treatment
_LEGITIMACY_SIGNALS = {"legit", "scam", "fake", "trustworthy", "real offer", "legitimate"}


def _generate_adversarial_query(
    original_query: str,
    domain: str,
    user_goal: str,
    entities: list[str],
) -> str:
    """
    Generate a single counter-evidence search query from the original.

    Strategy:
    - Legitimacy queries  → "complaints about X" / "scam reports X"
    - Finance decisions   → "<entity> analyst downgrade risks"
    - Health decisions    → "<entity> risks side effects dangers"
    - Compare queries     → "<entity> disadvantages drawbacks problems"
    - Everything else     → "<entity> criticism controversy problems"

    Returns a plain string ready to feed into Wikipedia opensearch.
    """
    q_lower = original_query.lower()

    # Finance signal override — "invest in X" may land in health/personal domain
    # due to "should i" personal signals, but intent is clearly financial
    _finance_keywords = {"invest", "stock", "share", "crypto", "bitcoin",
                         "etf", "portfolio", "trading", "buy or sell", "nasdaq"}
    if any(kw in q_lower for kw in _finance_keywords):
        domain = "finance"

    # Pick the most meaningful entity — skip short/generic ones
    primary = next(
        (e for e in entities if len(e) > 2 and e.lower() not in
         {"i", "we", "my", "the", "a", "an", "in", "on", "at"}),
        original_query.split()[-1]
    )

    # Special case: legitimacy / scam check
    if any(sig in q_lower for sig in _LEGITIMACY_SIGNALS) or user_goal == "decide":
        if domain in ("finance",):
            return f"{primary} risks downgrades bearish analyst"
        if domain == "health":
            return f"{primary} risks side effects adverse"
        # job/company legitimacy
        return f"{primary} controversy criticism problems"

    # Compare queries → highlight negatives
    if user_goal == "compare":
        return f"{primary} disadvantages drawbacks limitations criticism"

    # Domain-specific suffix
    suffixes = _ADVERSARIAL_SUFFIXES.get(domain, _ADVERSARIAL_SUFFIXES["general"])
    suffix_str = " ".join(suffixes[:3])  # use first 3 to keep query focused
    return f"{primary} {suffix_str}"


def _confidence(extract: str, query: str) -> float:
    """Score 0.70–0.95 based on keyword overlap between extract and query."""
    words = set(re.findall(r"\w+", query.lower()))
    words -= {"what", "who", "is", "the", "a", "an", "of", "in", "and", "are"}
    if not words:
        return 0.75
    hits = sum(1 for w in words if w in extract.lower())
    ratio = hits / len(words)
    return round(0.70 + ratio * 0.25, 2)


class AgentA(BaseAgent):
    AGENT_ID    = "A"
    TRUST_SCORE = 0.90

    async def _fetch(
        self, rewritten_query: str, query_result: QueryResult
    ) -> List[Evidence]:
        loop = asyncio.get_event_loop()

        # ── Decide whether to run an adversarial parallel search ──────────
        # Only fires for strict_verify / multi_source strategies, identified
        # by risk_level=high or (medium + decide goal).
        risk   = getattr(query_result, "risk_level", "low")
        goal   = getattr(query_result, "user_goal",  "learn")
        domain = getattr(query_result, "domain",     "general")
        run_adversarial = (
            risk == "high"
            or (risk == "medium" and goal == "decide")
            or goal == "compare"
        )

        if run_adversarial:
            adv_query = _generate_adversarial_query(
                original_query = query_result.raw_query,
                domain         = domain,
                user_goal      = goal,
                entities       = query_result.entities or [],
            )
            self._log.debug(f"  Adversarial query: {adv_query!r}")

            # Run confirmational + adversarial in parallel — no extra latency
            confirmational, adversarial = await asyncio.gather(
                loop.run_in_executor(None, self._wikipedia_search, rewritten_query, query_result, False),
                loop.run_in_executor(None, self._wikipedia_search, adv_query,       query_result, True),
            )
            from utils.metrics import OBSERVABILITY as _OBS
            _OBS.incr("agent_a.adversarial.fired", domain=domain, goal=goal)
            return confirmational + adversarial

        # Standard single-path search
        return await loop.run_in_executor(
            None, self._wikipedia_search, rewritten_query, query_result, False
        )

    def _wikipedia_search(
        self, rewritten_query: str, query_result: QueryResult,
        is_adversarial: bool = False,
    ) -> List[Evidence]:
        seen_titles: set[str] = set()
        evidence: List[Evidence] = []

        # 1. Try a context-aware lookup for each named entity
        entities = [
            e for e in (query_result.entities or [])
            if len(e) > 2 and e.lower() not in {
                "what", "who", "how", "why", "when", "where", "which",
                "the", "this", "that", "is", "are", "was", "were", "be",
                "ceo", "current", "exact",
            }
        ]
        for entity in entities[:3]:
            # Try most-specific title first, fall back to plain name
            page = None
            candidates = _candidate_titles(entity, query_result)
            for candidate in candidates:
                page = _direct_lookup(candidate, request_logger=self._log)
                if page:
                    self._log.debug(
                        f"  Agent A: '{entity}' resolved via '{candidate}'"
                    )
                    break
            if not page:
                # Entity-level search fallback protects ambiguous names like "Amazon"
                # when direct title lookup misses the right disambiguated article.
                for search_query in self._search_candidates(entity, query_result):
                    pages = _search_lookup(search_query, request_logger=self._log, limit=1)
                    if pages:
                        page = pages[0]
                        self._log.debug(
                            f"  Agent A: '{entity}' found via search '{search_query}'"
                        )
                        break
            if page and page.get("extract") and page["title"] not in seen_titles:
                seen_titles.add(page["title"])
                summary_extract = page["extract"]
                raw_extract = _page_extract_lookup(page["title"], request_logger=self._log) or summary_extract
                snippet = select_supporting_snippet(
                    raw_extract,
                    query=rewritten_query,
                    entities=query_result.entities,
                    fact_type=query_result.fact_type,
                    relation_type=query_result.relation_type,
                    answer_type=query_result.answer_type,
                    time_sensitive=query_result.time_sensitive,
                )
                url     = page["content_urls"]["desktop"]["page"]
                conf    = _confidence(raw_extract, rewritten_query)
                ev = self._make_evidence(
                    text   = snippet or summary_extract[:400],
                    source = f"Wikipedia — {page['title']} ({url})",
                    confidence = conf,
                    raw_text = raw_extract,
                )
                ev.is_adversarial = is_adversarial
                evidence.append(ev)
            if len(evidence) >= _MAX_ITEMS:
                break

        # 2. Search fallback if no entity hit
        if not evidence:
            pages = _search_lookup(rewritten_query, request_logger=self._log, limit=2)
            for page in pages:
                if page.get("extract") and page["title"] not in seen_titles:
                    seen_titles.add(page["title"])
                    summary_extract = page["extract"]
                    raw_extract = _page_extract_lookup(page["title"], request_logger=self._log) or summary_extract
                    snippet = select_supporting_snippet(
                        raw_extract,
                        query=rewritten_query,
                        entities=query_result.entities,
                        fact_type=query_result.fact_type,
                        relation_type=query_result.relation_type,
                        answer_type=query_result.answer_type,
                        time_sensitive=query_result.time_sensitive,
                    )
                    url     = page["content_urls"]["desktop"]["page"]
                    conf    = _confidence(raw_extract, rewritten_query)
                    ev = self._make_evidence(
                        text   = snippet or summary_extract[:400],
                        source = f"Wikipedia — {page['title']} ({url})",
                        confidence = conf,
                        raw_text = raw_extract,
                    )
                    ev.is_adversarial = is_adversarial
                    evidence.append(ev)
                if len(evidence) >= _MAX_ITEMS:
                    break

        if evidence:
            OBSERVABILITY.incr("agent_a.search.success", count=len(evidence))
        else:
            self._log.debug("  Agent A: no matching authoritative source found")
            OBSERVABILITY.incr("agent_a.search.empty", query=rewritten_query[:60])

        return evidence

    def _search_candidates(self, entity: str, query_result: QueryResult) -> list[str]:
        relation = (query_result.relation_type or "").lower()
        q_lower  = (query_result.canonical_query or "").lower()
        candidates: list[str] = []
        if relation in {"org_leader", "org_finance_leader", "org_founder"}:
            candidates.append(f"{entity} company")
        elif relation == "head_of_state":
            # Search the role article directly — avoids landing on the country article
            if "prime minister" in q_lower or " pm " in q_lower:
                candidates.append(f"Prime Minister of {entity}")
            elif "president" in q_lower:
                candidates.append(f"President of {entity}")
            else:
                candidates.append(f"Prime Minister of {entity}")
                candidates.append(f"President of {entity}")
        elif relation in {"winner", "live_score"}:
            candidates.append(f"{entity} sports team")
        elif relation == "capital":
            candidates.append(f"{entity} country")
        elif relation in {"sci_boiling_point", "sci_melting_point"}:
            candidates.append(f"{entity} chemical compound")
            candidates.append(entity)
        elif relation in {"sci_formula", "sci_atomic_property"}:
            candidates.append(f"{entity} chemical element")
            candidates.append(f"{entity} compound")
            candidates.append(entity)
        candidates.append(entity)
        return list(dict.fromkeys(candidate for candidate in candidates if candidate))
