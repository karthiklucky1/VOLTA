"""
Agent B — Smart Web Search with API Routing
─────────────────────────────────────────────
Routes to the best data source based on fact_type:

  market      → Alpha Vantage (stocks)              → fallback Brave → DDG
  sports_live → API-Sports (multi-sport live/result) → CricAPI (cricket detail)
                  → fallback Brave → DDG
  news_live   → GNews API or NewsAPI                → fallback Brave → DDG
  *           → Tavily (primary) → Brave → DDG

API-Sports covers: NBA, MLB, NFL, NHL, Soccer, Basketball, Hockey (100 req/day each, free).
CricAPI retained for ball-by-ball cricket detail not available in API-Sports.

Fallback chain for general queries:
  Tavily (built for AI, free 1000/month, no card)
    → Brave Search (paid, $5/1000 calls)
      → DuckDuckGo (no key, but blocks at scale)

API keys loaded from config (env vars). Every failure falls back gracefully.

Trust scores:
  0.85 — API-Sports structured live/result data
  0.82 — Alpha Vantage / CricAPI structured APIs
  0.78 — news APIs (GNews, NewsAPI)
  0.74 — Tavily (AI-optimised, clean pre-processed results)
  0.72 — Brave Search (official, structured)
  0.65 — DuckDuckGo (unofficial, can be stale)
"""

from __future__ import annotations

import asyncio
import datetime
import html
import re
import time
import urllib.parse
from typing import List, Optional, Tuple

from utils.models import Evidence, QueryResult
from utils.http import request_with_retries
from config import CONFIG
from utils.embeddings import backend as embedding_backend, semantic_similarity
from .base import BaseAgent

_COMPANY_ALIASES = {
    # Rebrands / holding-company names. This is entity linking, not query routing.
    "meta": ["Meta Platforms", "META"],
    "facebook": ["Meta Platforms", "META"],
    "google": ["Alphabet", "GOOGL", "GOOG"],
    "alphabet": ["Alphabet", "GOOGL", "GOOG"],
    "x": ["X Corp", "Twitter"],
    "twitter": ["X Corp", "Twitter"],
}


class AgentB(BaseAgent):
    AGENT_ID    = "B"
    TRUST_SCORE = 0.65

    @staticmethod
    def _dedupe_evidence(items: List[Evidence]) -> List[Evidence]:
        deduped: List[Evidence] = []
        seen: set[tuple[str, str]] = set()
        for item in items:
            key = (item.source, item.evidence_text)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    # ------------------------------------------------------------------
    # Main entry — route by fact_type
    # ------------------------------------------------------------------

    async def _fetch(
        self, rewritten_query: str, query_result: QueryResult
    ) -> List[Evidence]:
        loop = asyncio.get_event_loop()
        fact_type = query_result.fact_type

        if (
            fact_type == "market"
            and (CONFIG.api.alpha_vantage_key or CONFIG.api.twelve_data_key)
            and self._is_stock_quote_query(query_result)
        ):
            results = await loop.run_in_executor(
                None, self._stock_search, rewritten_query, query_result
            )
            if results:
                return results

        if fact_type == "sports_live":
            if self._is_cricket_query(query_result):
                if CONFIG.api.cric_api_key:
                    results = await loop.run_in_executor(
                        None, self._cricket_search, rewritten_query, query_result
                    )
                    if results:
                        return results
                return []
            # API-Sports handles all major sports (MLB, NBA, NFL, NHL, Soccer, Hockey)
            if CONFIG.api.apisports_key:
                results = await loop.run_in_executor(
                    None, self._apisports_search, rewritten_query, query_result
                )
                if results:
                    return results

        if fact_type == "news_live":
            results = await loop.run_in_executor(
                None, self._news_search, rewritten_query, query_result
            )
            if results:
                return results

        # General search — Tavily first, Brave second, DDG last resort
        if CONFIG.api.tavily_api_key:
            results = await loop.run_in_executor(
                None, self._tavily_search, rewritten_query
            )
            if results:
                return results

        if CONFIG.api.brave_search_key:
            results = await loop.run_in_executor(
                None, self._brave_search, rewritten_query
            )
            if results:
                return results

        # Final fallback — DuckDuckGo (no key needed, but can be blocked at scale)
        return await loop.run_in_executor(None, self._ddg_search, rewritten_query)

    async def query_direct_tools(
        self,
        raw_query: str,
        query_result: QueryResult,
    ) -> List[Evidence]:
        """
        API-first tool path used before any LLM generation.
        Only returns structured API evidence — never search-engine fallbacks.
        """
        loop = asyncio.get_event_loop()
        fact_type = query_result.fact_type

        if (
            fact_type == "market"
            and (CONFIG.api.alpha_vantage_key or CONFIG.api.twelve_data_key)
            and self._is_stock_quote_query(query_result)
        ):
            return await loop.run_in_executor(
                None, self._stock_direct_evidence, raw_query, query_result
            )
        if (
            fact_type == "sports_live"
            and CONFIG.api.cric_api_key
            and self._is_cricket_query(query_result)
        ):
            return await loop.run_in_executor(
                None, self._cricket_search, raw_query, query_result
            )
        if fact_type == "sports_live" and CONFIG.api.apisports_key:
            return await loop.run_in_executor(
                None, self._apisports_search, raw_query, query_result
            )
        if fact_type == "news_live" and (CONFIG.api.gnews_api_key or CONFIG.api.newsapi_key):
            return await loop.run_in_executor(
                None, self._news_direct_evidence, raw_query, query_result
            )
        return []

    def can_answer_directly(self, query_result: QueryResult) -> bool:
        fact_type = query_result.fact_type
        relation = (query_result.relation_type or "").lower()
        sports_direct = (
            fact_type == "sports_live"
            and bool(CONFIG.api.apisports_key or CONFIG.api.cric_api_key)
            and (
                query_result.verifiability == "current_state"
                or (relation == "winner" and query_result.verifiability == "historical")
            )
        )
        return (
            (
                fact_type == "market"
                and bool(CONFIG.api.alpha_vantage_key or CONFIG.api.twelve_data_key)
                and query_result.verifiability == "current_state"
                and self._is_stock_quote_query(query_result)
            )
            or sports_direct
            or (fact_type == "news_live" and bool(CONFIG.api.gnews_api_key or CONFIG.api.newsapi_key))
        )

    # ------------------------------------------------------------------
    # Stock / Finance — Alpha Vantage or Twelve Data
    # ------------------------------------------------------------------

    def _stock_search(self, query: str, query_result: QueryResult) -> List[Evidence]:
        """Pull real-time stock quote from available structured providers."""
        return self._stock_direct_evidence(query, query_result)

    def _stock_direct_evidence(self, query: str, query_result: QueryResult) -> List[Evidence]:
        symbol = self._extract_ticker(query, query_result)
        if not symbol:
            return []
        evidence: List[Evidence] = []
        if CONFIG.api.alpha_vantage_key:
            evidence.extend(self._alpha_vantage_search(symbol))
        if CONFIG.api.twelve_data_key:
            evidence.extend(self._twelve_data_search(symbol))
        return self._dedupe_evidence(evidence)

    def _alpha_vantage_search(self, symbol: str) -> List[Evidence]:
        try:
            url = (
                f"https://www.alphavantage.co/query"
                f"?function=GLOBAL_QUOTE"
                f"&symbol={symbol}"
                f"&apikey={CONFIG.api.alpha_vantage_key}"
            )
            resp = request_with_retries(
                "GET",
                url,
                request_name="Alpha Vantage",
                timeout=2.5,
                request_logger=self._log,
            )
            data = resp.json()
            quote = data.get("Global Quote", {})

            if not quote or not quote.get("05. price"):
                self._log.debug("  Alpha Vantage returned no quote data")
                return []

            price  = quote.get("05. price", "N/A")
            change = quote.get("09. change", "N/A")
            pct    = quote.get("10. change percent", "N/A")
            volume = quote.get("06. volume", "N/A")
            high   = quote.get("03. high", "N/A")
            low    = quote.get("04. low", "N/A")

            text = (
                f"{symbol} is currently trading at ${price}. "
                f"Today's change: {change} ({pct}). "
                f"Day range: ${low} - ${high}. Volume: {volume}."
            )
            self._log.debug(f"  Alpha Vantage: {symbol} @ ${price}")
            return [self._make_evidence(text, "Alpha Vantage (live)", 0.82)]

        except Exception as exc:
            self._log.warning(f"  Alpha Vantage failed: {exc}")
            return []

    def _twelve_data_search(self, symbol: str) -> List[Evidence]:
        """Twelve Data fallback for stock quotes (800 calls/day free)."""
        try:
            url = (
                f"https://api.twelvedata.com/quote"
                f"?symbol={symbol}"
                f"&apikey={CONFIG.api.twelve_data_key}"
            )
            resp = request_with_retries(
                "GET",
                url,
                request_name="Twelve Data",
                timeout=2.5,
                request_logger=self._log,
            )
            data = resp.json()
            if data.get("status") == "error" or not data.get("close"):
                self._log.debug(f"  Twelve Data: no data for {symbol}")
                return []
            price  = data.get("close", "N/A")
            change = data.get("change", "N/A")
            pct    = data.get("percent_change", "N/A")
            high   = data.get("high", "N/A")
            low    = data.get("low", "N/A")
            volume = data.get("volume", "N/A")
            text = (
                f"{symbol} is currently trading at ${price}. "
                f"Today's change: {change} ({pct}%). "
                f"Day range: ${low} - ${high}. Volume: {volume}."
            )
            self._log.debug(f"  Twelve Data: {symbol} @ ${price}")
            return [self._make_evidence(text, "Twelve Data (live)", 0.82)]
        except Exception as exc:
            self._log.warning(f"  Twelve Data failed: {exc}")
            return []

    def _extract_ticker(self, query: str, query_result: QueryResult) -> Optional[str]:
        """Resolve a market subject to a tradable symbol without a hardcoded company map."""
        linked = query_result.linked_entities or {}
        if linked.get("ticker"):
            return linked["ticker"].upper()

        # Check if query contains a direct ticker pattern (2-5 uppercase letters)
        match = re.search(r"\b([A-Z]{2,5})\b", query)
        if match:
            return match.group(1)

        subject = linked.get("subject")
        if not subject:
            for entity in query_result.entities:
                if entity and not entity.isdigit():
                    subject = entity
                    break
        if subject:
            # Strip leading articles so "the Apple" → "Apple" for symbol lookup
            subject = re.sub(r"^(?:the|a|an)\s+", "", subject.strip(), flags=re.IGNORECASE)
            subject = re.sub(r"(?:'s|’s)\b", "", subject, flags=re.IGNORECASE).strip()
        if not subject:
            return None
        return self._resolve_symbol(subject)

    def _resolve_symbol(self, subject: str) -> Optional[str]:
        """Resolve a company name via Alpha Vantage first, then Twelve Data."""
        subjects = self._symbol_subject_candidates(subject)
        for candidate in subjects:
            subject_lower = candidate.lower().strip()
            subject_tokens = set(re.findall(r"[a-z0-9]+", subject_lower))

            if CONFIG.api.alpha_vantage_key:
                try:
                    encoded = urllib.parse.quote(candidate)
                    url = (
                        f"https://www.alphavantage.co/query"
                        f"?function=SYMBOL_SEARCH"
                        f"&keywords={encoded}"
                        f"&apikey={CONFIG.api.alpha_vantage_key}"
                    )
                    resp = request_with_retries(
                        "GET",
                        url,
                        request_name="Alpha Vantage symbol search",
                        timeout=2.5,
                        request_logger=self._log,
                    )
                    matches = resp.json().get("bestMatches", [])
                    symbol = self._pick_symbol_match(
                        matches,
                        subject_lower=subject_lower,
                        subject_tokens=subject_tokens,
                        name_key="2. name",
                        symbol_key="1. symbol",
                        instrument_key="3. type",
                        region_key="4. region",
                        match_score_key="9. matchScore",
                    )
                    if symbol:
                        return symbol
                except Exception as exc:
                    self._log.warning(f"  Alpha Vantage symbol search failed: {exc}")

            if CONFIG.api.twelve_data_key:
                try:
                    encoded = urllib.parse.quote(candidate)
                    url = (
                        f"https://api.twelvedata.com/symbol_search"
                        f"?symbol={encoded}"
                        f"&outputsize=12"
                        f"&apikey={CONFIG.api.twelve_data_key}"
                    )
                    resp = request_with_retries(
                        "GET",
                        url,
                        request_name="Twelve Data symbol search",
                        timeout=2.5,
                        request_logger=self._log,
                    )
                    data = resp.json()
                    matches = data.get("data", []) if isinstance(data, dict) else []
                    symbol = self._pick_symbol_match(
                        matches,
                        subject_lower=subject_lower,
                        subject_tokens=subject_tokens,
                        name_key="instrument_name",
                        symbol_key="symbol",
                        instrument_key="instrument_type",
                        region_key="country",
                        match_score_key="",
                    )
                    if symbol:
                        return symbol
                except Exception as exc:
                    self._log.warning(f"  Twelve Data symbol search failed: {exc}")
        return None

    def _symbol_subject_candidates(self, subject: str) -> list[str]:
        """
        Try the literal subject first, then a few canonical company aliases.
        This keeps symbol resolution robust for rebrands like Meta/Facebook and
        holding-company names like Google/Alphabet.
        """
        base = subject.strip()
        candidates = [base]
        alias_key = base.lower()
        for alias in _COMPANY_ALIASES.get(alias_key, []):
            if alias not in candidates:
                candidates.append(alias)
        return candidates

    def _pick_symbol_match(
        self,
        matches: list[dict],
        *,
        subject_lower: str,
        subject_tokens: set[str],
        name_key: str,
        symbol_key: str,
        instrument_key: str,
        region_key: str,
        match_score_key: str,
    ) -> Optional[str]:
        if not matches:
            return None

        def _name_has_exact_subject_token(name_tokens: set[str]) -> bool:
            return bool(subject_tokens) and subject_tokens.issubset(name_tokens)

        def _score(match_row: dict) -> tuple[int, float]:
            region = (match_row.get(region_key) or "").lower()
            exchange = (
                match_row.get("exchange")
                or match_row.get("mic_code")
                or match_row.get("8. currency")
                or ""
            ).lower()
            instrument = (match_row.get(instrument_key) or "").lower()
            name = (match_row.get(name_key) or "").lower()
            symbol = (match_row.get(symbol_key) or "").upper()
            name_tokens = set(re.findall(r"[a-z0-9]+", name))
            overlap = (
                len(subject_tokens & name_tokens) / max(len(subject_tokens), 1)
                if subject_tokens else 0.0
            )
            exactish = int(
                name == subject_lower
                or name.startswith(subject_lower + " ")
                or subject_lower == symbol.lower()
            )
            token_exact = int(_name_has_exact_subject_token(name_tokens))
            corporate_bonus = int(any(tok in name_tokens for tok in {"inc", "corporation", "corp", "company", "platforms"}))
            distractor_penalty = int(any(tok in name_tokens for tok in {"reit", "hospitality", "trust", "properties", "fund", "income"}))
            otc_penalty = int(any(tok in exchange for tok in {"otc", "pink", "otcpk"}))
            shortness = -abs(len(name_tokens) - len(subject_tokens))
            score = float(match_row.get(match_score_key) or 0.0) if match_score_key else 0.0
            return (
                int(instrument in {"equity", "etf", "common_stock", "common stock", "stock"}),
                int("united states" in region or "usa" in region or "us" == region),
                token_exact,
                exactish,
                score,
                corporate_bonus,
                -otc_penalty,
                -distractor_penalty,
                overlap,
                shortness,
            )

        best = max(matches, key=_score)
        symbol = (best.get(symbol_key) or "").upper()
        instrument = (best.get(instrument_key) or "").lower()
        name = (best.get(name_key) or "").lower()
        name_tokens = set(re.findall(r"[a-z0-9]+", name))
        if not symbol or instrument not in {"equity", "etf", "common_stock", "common stock", "stock"}:
            return None
        if not (
            subject_lower == symbol.lower()
            or subject_lower in name
            or (subject_tokens and subject_tokens.issubset(name_tokens))
        ):
            # Reject weak fuzzy matches like Meta → MTTAF / Metalpha.
            return None
        return symbol

    def _is_stock_quote_query(self, query_result: QueryResult) -> bool:
        raw = (query_result.raw_query or query_result.canonical_query or "").lower()
        # General market overview queries ("how is the market today", "stock market today")
        # are not specific stock price lookups — reject them so they fall through to web search.
        _general_market_sigs = (
            "stock market", "the market", "market today", "market doing",
            "market performance", "dow jones", "s&p", "nasdaq", "market index",
            "market indices", "market overview",
        )
        if any(sig in raw for sig in _general_market_sigs):
            return False
        if query_result.target_variable == "stock_price" and query_result.answer_modality == "value":
            return True
        if (query_result.relation_type or "").lower() == "price_quote":
            # Only treat price_quote as a stock lookup when there's a specific company/ticker
            linked = query_result.linked_entities or {}
            has_specific = bool(
                linked.get("ticker") or linked.get("subject") or query_result.entities
            )
            return has_specific
        if (query_result.relation_type or "").lower() not in {"", "unknown"}:
            return False
        return any(
            signal in raw
            for signal in ("stock", "share price", "stock price", "quote", "trading at", "ticker")
        )

    def _is_live_score_query(self, query_result: QueryResult) -> bool:
        if query_result.target_variable == "live_score" and query_result.answer_modality == "value":
            return True
        if (query_result.relation_type or "").lower() == "live_score":
            return True
        if (query_result.relation_type or "").lower() not in {"", "unknown"}:
            return False
        query = (query_result.raw_query or query_result.canonical_query or "").lower()
        if any(signal in query for signal in ("who won", "last match", "previous match", "match result", "result")):
            return False
        return any(
            signal in query
            for signal in ("live", "current score", "live score", "scores", "scorecard", "playing now")
        )

    # ------------------------------------------------------------------
    # Sports Live / Results — API-Sports (multi-sport)
    # ------------------------------------------------------------------

    # Maps detected league/team keywords → (sport_key, base_url, league_ids)
    # league_ids: list of API-Sports league IDs to filter results (empty = all)
    #
    # FIX-MEDIUM-2: Ambiguous team names (rangers/giants/cardinals/panthers/jets) appear
    # in multiple sports. Each entry lists them only in the sport where they are primary.
    # Context disambiguators like "nhl rangers" / "baseball rangers" are also listed so
    # an explicit sport word breaks the tie correctly.  The router iterates in order and
    # returns the FIRST match, so order encodes priority (NHL before MLB for "rangers").
    #
    # Immutable tuples prevent accidental runtime mutation (FIX-LOW-13).
    _SPORT_ROUTER: Tuple[dict, ...] = (
        {
            "sport":      "NHL / Hockey",
            "base_url":   "https://v1.hockey.api-sports.io",
            # rangers + hockey context — checked before MLB so "rangers game" → NHL when
            # accompanied by hockey signals; falls through to MLB otherwise.
            "keywords":   frozenset({
                "bruins", "canadiens", "maple leafs", "blackhawks",
                "red wings", "penguins", "capitals", "lightning", "oilers",
                "flames", "canucks", "senators", "sabres", "flyers",
                "devils", "islanders", "blues", "ducks", "kings", "sharks",
                "avalanche", "coyotes", "predators", "wild", "golden knights",
                "nhl", "hockey", "stanley cup",
                # Disambiguated shared names
                "nhl rangers", "hockey rangers", "nhl panthers", "hockey panthers",
                "nhl jets",
            }),
            "league_ids": (57,),  # NHL
        },
        {
            "sport":      "NFL / American Football",
            "base_url":   "https://v1.american-football.api-sports.io",
            "keywords":   frozenset({
                "patriots", "cowboys", "packers", "steelers", "ravens",
                "chiefs", "eagles", "niners", "49ers", "seahawks", "rams",
                "bears", "bills", "dolphins", "broncos",
                "raiders", "chargers", "colts", "titans", "jaguars",
                "texans", "falcons", "saints", "buccaneers",
                "lions", "vikings", "bengals", "browns",
                "nfl", "american football", "super bowl",
                # Disambiguated shared names
                "nfl giants", "football giants", "nfl panthers", "nfl cardinals",
                "nfl jets", "nfl rangers",
            }),
            "league_ids": (1,),   # NFL
        },
        {
            "sport":      "MLB / Baseball",
            "base_url":   "https://v1.baseball.api-sports.io",
            "keywords":   frozenset({
                "red sox", "yankees", "dodgers", "cubs", "astros",
                "mets", "braves", "phillies", "padres", "mariners",
                "tigers", "royals", "brewers", "twins", "white sox",
                "guardians", "rays", "orioles", "pirates",
                "rockies", "diamondbacks", "athletics", "blue jays",
                "mlb", "baseball", "world series",
                # Shared names — default to baseball when no sport context
                "rangers", "giants", "cardinals",
            }),
            "league_ids": (1,),   # MLB
        },
        {
            "sport":      "NBA / Basketball",
            "base_url":   "https://v2.nba.api-sports.io",
            "keywords":   frozenset({
                "lakers", "celtics", "warriors", "bulls", "heat", "nets",
                "knicks", "sixers", "bucks", "suns", "nuggets", "clippers",
                "raptors", "mavs", "mavericks", "spurs", "rockets", "thunder",
                "jazz", "pelicans", "hawks", "hornets", "wizards", "pacers",
                "pistons", "cavs", "cavaliers", "timberwolves", "blazers",
                "grizzlies", "magic", "nba", "basketball",
                # Shared names — default to NBA when no sport context
                "heat game", "heat score",
            }),
            "league_ids": (12,),  # NBA
        },
        {
            "sport":      "Soccer / Football",
            "base_url":   "https://v3.football.api-sports.io",
            "keywords":   frozenset({
                "premier league", "la liga", "bundesliga", "serie a", "ligue 1",
                "champions league", "europa league", "mls", "arsenal", "chelsea",
                "manchester", "liverpool", "barcelona", "real madrid", "juventus",
                "psg", "bayern", "dortmund", "ajax", "inter milan", "ac milan",
                "atletico", "napoli", "roma", "fiorentina", "sevilla",
                "soccer", "football match", "epl", "fifa",
            }),
            "league_ids": (),    # no filter — too many leagues
        },
        {
            "sport":      "Basketball (International)",
            "base_url":   "https://v1.basketball.api-sports.io",
            "keywords":   frozenset({
                "euroleague", "fiba", "euro basketball", "ncaa basketball",
                "march madness", "college basketball",
            }),
            "league_ids": (),
        },
    )

    _SPORT_SEMANTIC_PROTOTYPES: dict = {
        "MLB / Baseball": (
            "who won the last yankees game",
            "baseball live score",
            "mlb game result",
        ),
        "NBA / Basketball": (
            "who won the last lakers game",
            "basketball live score",
            "nba game result",
        ),
        "NFL / American Football": (
            "who won the last chiefs game",
            "football live score",
            "nfl game result",
        ),
        "NHL / Hockey": (
            "who won the last bruins game",
            "hockey live score",
            "nhl game result",
        ),
        "Soccer / Football": (
            "who won the latest arsenal match",
            "soccer live score",
            "premier league result",
        ),
        "Basketball (International)": (
            "euroleague basketball score",
            "college basketball result",
        ),
    }

    def _detect_sport(self, query: str, query_result: QueryResult) -> Optional[dict]:
        """
        Match the query against team/league keywords to pick the right sport API.
        Returns the matching sport dict or None if no match.

        Ambiguous team names (Rangers, Giants, Cardinals, Panthers) are resolved by
        checking for sport-specific context words first.  The router tuple is ordered
        so that sports with more unique team names come before sports that reuse names.
        """
        if self._is_cricket_query(query_result):
            return None  # Cricket is handled separately via CricAPI.

        q_lower = (query or "").lower()
        subject = (
            (query_result.linked_entities or {}).get("subject", "") or ""
        ).lower()
        search_text = q_lower + " " + subject

        for sport in self._SPORT_ROUTER:
            for kw in sport["keywords"]:
                if kw in search_text:
                    self._log.debug(f"  API-Sports: detected sport={sport['sport']} via keyword={kw!r}")
                    return sport

        # Semantic fallback reduces dependence on explicit team keyword lists for paraphrases/aliases.
        if embedding_backend() != "mock" and search_text.strip():
            best_sport = None
            best_score = 0.0
            for sport in self._SPORT_ROUTER:
                prototypes = self._SPORT_SEMANTIC_PROTOTYPES.get(sport["sport"], [])
                if not prototypes:
                    continue
                score = max(semantic_similarity(search_text[:240], sample) for sample in prototypes)
                if score > best_score:
                    best_score = score
                    best_sport = sport
            if best_sport and best_score >= 0.60:
                self._log.debug(
                    f"  API-Sports: detected sport={best_sport['sport']} via semantic fallback score={best_score:.2f}"
                )
                return best_sport

        return None

    def _apisports_search(
        self, query: str, query_result: QueryResult
    ) -> List[Evidence]:
        """
        Unified API-Sports router: handles both live scores and recent results.
        Detects the sport from the query, then calls the correct endpoint.
        """
        sport = self._detect_sport(query, query_result)
        if sport is None:
            self._log.debug("  API-Sports: no sport detected — skipping")
            return []

        relation = (query_result.relation_type or "").lower()
        is_winner_query = relation == "winner" or any(
            sig in query.lower()
            for sig in ("who won", "won the last", "won the latest", "last game", "recent game",
                        "last match", "recent match", "match result", "game result",
                        "last ipl", "latest ipl", "ipl result", "ipl winner")
        )

        if is_winner_query:
            return self._apisports_results(query, query_result, sport)
        else:
            return self._apisports_live(query, query_result, sport)

    def _apisports_negative(
        self,
        message: str,
        source: str,
        confidence: float = 0.75,
    ) -> List[Evidence]:
        return [self._make_evidence(f"[NO_RESULT] {message}", source, confidence)]

    def _apisports_plan_limited(
        self,
        sport_name: str,
        mode: str,
    ) -> List[Evidence]:
        return self._apisports_negative(
            f"{mode} {sport_name} data is not available from the configured API-Sports plan for the current season.",
            f"API-Sports ({mode.lower()})",
        )

    def _game_is_live_now(self, game: dict) -> bool:
        """
        Treat a game as live only when it is not finished and not merely scheduled.
        """
        if self._game_is_finished(game):
            return False
        status = game.get("status", {})
        short = (status.get("short", "") or "").upper().strip()
        long_ = (status.get("long", "") or status.get("description", "") or "").lower()
        if short in {"NS", "TBD", "PST", "POST", "CANC", "SUSP", "ABD"}:
            return False
        if any(token in long_ for token in ("not started", "scheduled", "postponed", "cancelled", "to be defined")):
            return False
        return bool(short or long_)

    def _apisports_live(
        self, query: str, query_result: QueryResult, sport: dict
    ) -> List[Evidence]:
        """Fetch live/in-progress games for the detected sport."""
        try:
            base_url = sport["base_url"]
            headers  = {"x-apisports-key": CONFIG.api.apisports_key}
            today    = datetime.date.today()

            # Soccer supports a dedicated live filter. Other API-Sports products need
            # today's board for the active season, then snippet-level live filtering.
            is_soccer = "football.api-sports" in base_url
            live_endpoint = "/fixtures" if is_soccer else "/games"
            if is_soccer:
                params: dict = {"live": "all"}
                if sport["league_ids"]:
                    params["league"] = sport["league_ids"][0]
            else:
                params = {
                    "season": self._season_for_sport(base_url),
                    "date": str(today),
                }
                if sport["league_ids"]:
                    params["league"] = sport["league_ids"][0]

            resp = request_with_retries(
                "GET",
                base_url + live_endpoint,
                headers=headers,
                params=params,
                request_name=f"API-Sports live ({sport['sport']})",
                timeout=3.0,
                request_logger=self._log,
            )
            data   = resp.json()
            errors = data.get("errors", {})
            if errors:
                self._log.warning(f"  API-Sports live error: {errors}")
                if "plan" in errors:
                    return self._apisports_plan_limited(sport["sport"], "Live")
                return self._apisports_negative(
                    f"Live {sport['sport']} data is temporarily unavailable from API-Sports.",
                    "API-Sports (live)",
                )

            games = data.get("response", [])
            if not is_soccer:
                games = [g for g in games if self._game_is_live_now(g)]
            if not games:
                return self._apisports_negative(
                    f"No live {sport['sport']} games currently in progress.",
                    "API-Sports (live)",
                    0.80,
                )

            # Filter to the specific team if subject is known
            subject = (
                (query_result.linked_entities or {}).get("subject", "") or ""
            ).lower().strip()
            if subject:
                games = [g for g in games if self._game_involves_subject(g, subject)]
                if not games:
                    return self._apisports_negative(
                        f"No live {sport['sport']} game found involving {subject.title()} right now.",
                        "API-Sports (live)",
                        0.80,
                    )

            texts = []
            for g in games[:3]:
                texts.append(self._format_game(g, sport["sport"], live=True))

            text = " || ".join(t for t in texts if t)
            self._log.debug(f"  API-Sports live: {len(games)} game(s) for {sport['sport']}")
            return [self._make_evidence(text, "API-Sports (live)", 0.85)]

        except Exception as exc:
            self._log.warning(f"  API-Sports live failed: {exc}")
            return self._apisports_negative(
                f"Live {sport['sport']} data is temporarily unavailable from API-Sports.",
                "API-Sports (live)",
            )

    @staticmethod
    def _season_for_sport(base_url: str) -> int:
        """
        Return the correct API-Sports season integer for the given sport.

        FIX-MEDIUM-1: Each sport has its own season calendar.
          MLB:  Mar–Oct  → season = current year
          NBA:  Oct–Jun  → season = year the season started (e.g. 2025 for 2025-26)
          NHL:  Oct–Jun  → same as NBA
          NFL:  Sep–Feb  → season = year the season started
          Soccer: varies → use current calendar year; API-Sports accepts it
        """
        today = datetime.date.today()
        m = today.month

        if "baseball.api-sports" in base_url:
            # MLB runs March–October; use current year
            return today.year
        if "nba.api-sports" in base_url:
            # NBA season starts October; if we're Jan–Sep the season started last year
            return today.year if m >= 10 else today.year - 1
        if "hockey.api-sports" in base_url:
            # NHL same calendar as NBA
            return today.year if m >= 10 else today.year - 1
        if "american-football.api-sports" in base_url:
            # NFL starts September; Jan–Aug → previous season
            return today.year if m >= 9 else today.year - 1
        # Default / soccer: use current calendar year
        return today.year

    def _apisports_results(
        self, query: str, query_result: QueryResult, sport: dict
    ) -> List[Evidence]:
        """Fetch recent completed game results for the detected sport.

        FIX-HIGH-1: Use a 10-day date window instead of fetching the full season.
        FIX-MEDIUM-3: Soccer status filter includes FT, AET, and PEN so cup/CL
                      games that go to extra time or penalties are included.
        """
        try:
            base_url  = sport["base_url"]
            headers   = {"x-apisports-key": CONFIG.api.apisports_key}
            is_soccer = "football.api-sports" in base_url

            today     = datetime.date.today()
            last_week = today - datetime.timedelta(days=10)
            subject   = (
                (query_result.linked_entities or {}).get("subject", "") or ""
            ).lower().strip()

            if is_soccer:
                endpoint = "/fixtures"
                # FIX-MEDIUM-3: include AET (after extra time) and PEN (penalties)
                params   = {
                    "status": "FT-AET-PEN",
                    "from":   str(last_week),
                    "to":     str(today),
                }
                if sport["league_ids"]:
                    params["league"] = sport["league_ids"][0]
                    params["season"] = self._season_for_sport(base_url)
                resp = request_with_retries(
                    "GET",
                    base_url + endpoint,
                    headers=headers,
                    params=params,
                    request_name=f"API-Sports results ({sport['sport']})",
                    timeout=3.0,
                    request_logger=self._log,
                )
                data   = resp.json()
                errors = data.get("errors", {})
                if errors:
                    self._log.warning(f"  API-Sports results error: {errors}")
                    if "plan" in errors:
                        return self._apisports_plan_limited(sport["sport"], "Recent-result")
                    return self._apisports_negative(
                        f"Recent {sport['sport']} results are temporarily unavailable from API-Sports.",
                        "API-Sports (results)",
                    )

                games = data.get("response", [])
                completed = [g for g in games if self._game_is_finished(g)]
                if subject:
                    completed = [g for g in completed if self._game_involves_subject(g, subject)]
            else:
                endpoint = "/games"
                season   = self._season_for_sport(base_url)
                completed = []
                for days_back in range(0, 8):
                    params = {
                        "season": season,
                        "date": str(today - datetime.timedelta(days=days_back)),
                    }
                    if sport["league_ids"]:
                        params["league"] = sport["league_ids"][0]
                    resp = request_with_retries(
                        "GET",
                        base_url + endpoint,
                        headers=headers,
                        params=params,
                        request_name=f"API-Sports results ({sport['sport']})",
                        timeout=3.0,
                        request_logger=self._log,
                    )
                    data = resp.json()
                    errors = data.get("errors", {})
                    if errors:
                        self._log.warning(f"  API-Sports results error: {errors}")
                        if "plan" in errors:
                            return self._apisports_plan_limited(sport["sport"], "Recent-result")
                        return self._apisports_negative(
                            f"Recent {sport['sport']} results are temporarily unavailable from API-Sports.",
                            "API-Sports (results)",
                        )
                    games = data.get("response", [])
                    batch = [g for g in games if self._game_is_finished(g)]
                    if subject:
                        batch = [g for g in batch if self._game_involves_subject(g, subject)]
                    if batch:
                        completed = batch
                        break

            if not completed:
                if subject:
                    return self._apisports_negative(
                        f"No recent completed {sport['sport']} games found for {subject.title()}.",
                        "API-Sports (results)",
                    )
                return self._apisports_negative(
                    f"No recent completed {sport['sport']} games were found.",
                    "API-Sports (results)",
                )

            # Sort by most recent and take the last 2
            completed = sorted(
                completed,
                key=lambda g: g.get("date", g.get("fixture", {}).get("date", "")),
                reverse=True,
            )[:2]

            texts = [self._format_game(g, sport["sport"], live=False) for g in completed]
            text  = " || ".join(t for t in texts if t)
            self._log.debug(f"  API-Sports results: {len(completed)} recent game(s) for {sport['sport']}")
            return [self._make_evidence(text, "API-Sports (results)", 0.85)]

        except Exception as exc:
            self._log.warning(f"  API-Sports results failed: {exc}")
            return self._apisports_negative(
                f"Recent {sport['sport']} results are temporarily unavailable from API-Sports.",
                "API-Sports (results)",
            )

    def _game_involves_subject(self, game: dict, subject: str) -> bool:
        """Check whether a subject team name appears in this game's teams."""
        teams = game.get("teams", {})
        home  = (teams.get("home", {}).get("name", "") or "").lower()
        away  = (
            teams.get("away", {})
            or teams.get("visitors", {})
            or teams.get("road", {})
        ).get("name", "").lower()
        return subject in home or subject in away

    # FIX-MEDIUM-4: use short status codes exclusively.
    # "final" as a substring of long_ matched "final quarter" (in-progress Q4).
    # Short codes are authoritative and unambiguous in the API-Sports schema.
    _FINISHED_STATUS_CODES: frozenset = frozenset({
        # Soccer
        "FT", "AET", "PEN",
        # Basketball / NBA  (API-Sports uses "FT" for finished NBA too)
        "AOT",   # after overtime
        # Baseball (API-Sports uses NS/1-9/F/FT/CANC/INT/ABD/WO)
        "F", "FT",
        # NFL / Hockey
        "FT", "AOT",
    })

    def _game_is_finished(self, game: dict) -> bool:
        """
        Return True only when the short status code is an unambiguous end-of-game code.

        FIX-MEDIUM-4: previously used substring match on long description, which
        caused "final quarter" (an in-progress Q4 game) to be counted as finished.
        """
        status = game.get("status", {})
        short  = (status.get("short", "") or "").upper().strip()
        return short in self._FINISHED_STATUS_CODES

    @staticmethod
    def _safe_score(value) -> str:
        """
        FIX-HIGH-2: int(0) is falsy — 'or' chains collapse a 0 score to the
        next candidate.  This helper treats 0 as a valid score and only falls
        back to '?' when the value is genuinely absent (None).
        """
        if value is None:
            return "?"
        return str(value)

    def _format_game(self, game: dict, sport_name: str, live: bool) -> str:
        """Format a game dict into a readable evidence string."""
        teams = game.get("teams", {})
        home_team = teams.get("home", {})
        away_team = (
            teams.get("away", {})
            or teams.get("visitors", {})
            or teams.get("road", {})
        )
        home_name = home_team.get("name", "Home")
        away_name = away_team.get("name", "Away")

        # FIX-HIGH-2: use explicit None checks — never let 0 fall through to "?"
        scores     = game.get("scores", {})
        home_raw   = (scores.get("home") or {})
        away_raw   = (scores.get("away") or {})
        home_score = self._safe_score(
            home_raw.get("total") if home_raw.get("total") is not None
            else home_raw.get("points") if home_raw.get("points") is not None
            else game.get("home_score")
        )
        away_score = self._safe_score(
            away_raw.get("total") if away_raw.get("total") is not None
            else away_raw.get("points") if away_raw.get("points") is not None
            else game.get("away_score")
        )

        # Soccer uses goals object, not scores
        if "fixture" in game:
            goals      = game.get("goals") or {}
            home_score = self._safe_score(goals.get("home"))
            away_score = self._safe_score(goals.get("away"))

        status = game.get("status", {})
        status_text = status.get("long", "") or status.get("description", "")
        period      = status.get("short", "")

        if live:
            return (
                f"{away_name} {away_score} – {home_score} {home_name} "
                f"({period} {status_text})."
            )
        else:
            # Determine winner for result queries
            try:
                h = int(home_score)
                a = int(away_score)
                if h > a:
                    winner = home_name
                elif a > h:
                    winner = away_name
                else:
                    winner = "Draw"
            except (TypeError, ValueError):
                winner = "Unknown"

            date_str = (
                game.get("date", "")
                or game.get("fixture", {}).get("date", "")
            )[:10]
            return (
                f"{away_name} {away_score} – {home_score} {home_name} "
                f"({date_str}). Winner: {winner}."
            )

    def _is_cricket_query(self, query_result: QueryResult) -> bool:
        """Return True if this is specifically a cricket query (uses CricAPI for detail)."""
        q = (query_result.raw_query or query_result.canonical_query or "").lower()
        # FIX-MEDIUM-5: removed bare "over" — it is too common an English word
        # ("game over the weekend", "over the past week") and causes false cricket
        # classification.  Cricket-specific compounds ("run rate", "ball by ball") are
        # retained and are unambiguous.
        return any(
            sig in q
            for sig in ("cricket", "ipl", "test match", "odi", "t20", "wicket",
                        "bowling", "batting", "ball by ball", "run rate", "scorecard",
                        "cric", "bcci", "ind vs", "pak vs", "aus vs", "eng vs",
                        "over by over", "per over")
        )

    # ------------------------------------------------------------------
    # Sports / Cricket Live — CricAPI (retained for cricket detail)
    # ------------------------------------------------------------------

    def _cricket_search(self, query: str, query_result: Optional[QueryResult] = None) -> List[Evidence]:
        """Route cricket queries to live, standings, or completed-result endpoints."""
        relation = ((query_result.relation_type or "") if query_result else "").lower()
        raw_query = ((query_result.raw_query or "") if query_result else "").lower()
        _standings_sigs = ("points table", "standings", "leaderboard", "league table", "ranking", "points tally")
        is_standings_query = any(sig in query.lower() or sig in raw_query for sig in _standings_sigs)
        if is_standings_query:
            return self._cricket_points_table_search(query, query_result)
        is_result_query = relation == "winner" or any(
            sig in query.lower()
            for sig in ("who won", "last match", "latest match", "recent match", "match result", "result")
        )
        if is_result_query:
            return self._cricket_results_search(query, query_result)
        return self._cricket_live_search(query, query_result)

    def _cricket_live_search(self, query: str, query_result: Optional[QueryResult] = None) -> List[Evidence]:
        """Fetch strictly live/in-progress cricket scores from CricAPI."""
        try:
            url = (
                f"https://api.cricapi.com/v1/currentMatches"
                f"?apikey={CONFIG.api.cric_api_key}&offset=0"
            )
            resp = request_with_retries(
                "GET",
                url,
                request_name="CricAPI",
                timeout=2.5,
                request_logger=self._log,
            )
            data = resp.json()

            if data.get("status") != "success":
                return []

            matches = data.get("data", [])
            # currentMatches can include recently completed fixtures; keep only in-progress games here.
            matches = [m for m in matches if self._cricket_match_is_live(m)]
            if not matches:
                return [self._make_evidence(
                    "[NO_RESULT] No live cricket matches currently in progress.",
                    "CricAPI", 0.75
                )]

            subject = ""
            if query_result:
                linked = query_result.linked_entities or {}
                subject = (linked.get("competition_subject") or linked.get("subject") or "").lower().strip()
            if subject:
                filtered = [
                    m for m in matches
                    if subject in (m.get("name", "") or "").lower()
                    or subject in (m.get("series", "") or "").lower()
                ]
                if not filtered:
                    return [self._make_evidence(
                        f"[NO_RESULT] No cricket matches found for {subject.upper() if len(subject) <= 5 else subject.title()}.",
                        "CricAPI", 0.75
                    )]
                matches = filtered

            matches = matches[:3]
            texts = []
            for m in matches:
                name   = m.get("name", "Unknown match")
                status = m.get("status", "")
                score  = m.get("score", [])
                score_str = " | ".join(
                    f"{s.get('inning','')}: {s.get('r',0)}/{s.get('w',0)} ({s.get('o',0)} ov)"
                    for s in score
                ) if score else "Score not available"
                texts.append(f"{name}: {score_str}. Status: {status}")

            text = " || ".join(texts)
            self._log.debug(f"  CricAPI: {len(matches)} live match(es)")
            return [self._make_evidence(text, "CricAPI (live)", 0.85)]

        except Exception as exc:
            self._log.warning(f"  CricAPI failed: {exc}, falling back to DDG")
            return []

    def _cricket_results_search(self, query: str, query_result: Optional[QueryResult] = None) -> List[Evidence]:
        """Fetch recent completed cricket results from CricAPI for winner/last-match queries."""
        subject = ""
        if query_result:
            linked = query_result.linked_entities or {}
            subject = (linked.get("competition_subject") or linked.get("subject") or "").strip()

        series_matches = self._cricket_series_matches(subject)
        if series_matches:
            # series_info is already scoped to the named competition (for example IPL),
            # so re-filtering by the short alias can accidentally throw out every match.
            completed = self._recent_completed_cricket_matches(series_matches, "")
            if completed:
                text = " || ".join(self._format_cricket_result(m) for m in completed[:2])
                self._log.debug(f"  CricAPI results: {len(completed[:2])} completed series match(es) for {subject or 'query'}")
                return [self._make_evidence(text, "CricAPI (results)", 0.85)]

        recent_matches = self._cricket_recent_matches(subject)
        if recent_matches:
            text = " || ".join(self._format_cricket_result(m) for m in recent_matches[:2])
            self._log.debug(f"  CricAPI results: {len(recent_matches[:2])} completed recent match(es) for {subject or 'query'}")
            return [self._make_evidence(text, "CricAPI (results)", 0.85)]

        # Fallback: if no completed match data available, infer winner from points table rank #1
        if subject:
            winner_evidence = self._cricket_winner_from_points_table(subject)
            if winner_evidence:
                return winner_evidence

        subject_display = subject.upper() if subject and len(subject) <= 5 else subject.title() if subject else "that cricket query"
        return [self._make_evidence(
            f"[NO_RESULT] No recent completed cricket matches found for {subject_display}.",
            "CricAPI", 0.75
        )]

    def _cricket_winner_from_points_table(self, subject: str) -> List[Evidence]:
        """Infer the competition winner from the points table (rank #1 = most points)."""
        try:
            import requests as _req
            # Strip year digits to get the base competition name (e.g. "Ipl 2025" → "IPL")
            base_subject = re.sub(r"\s*\d{4}\s*", "", subject).strip().upper()
            search_term = base_subject if base_subject else subject
            resp = _req.get(
                "https://api.cricapi.com/v1/series",
                params={"apikey": CONFIG.api.cric_api_key, "offset": 0, "search": search_term},
                timeout=1.5,
            )
            data = resp.json()
            if data.get("status") != "success":
                return []
            series = data.get("data", [])
            if not series:
                return []
            best = max(series, key=self._cricket_series_score)
            series_id = best.get("id")
            series_name = best.get("name", subject.upper())
            if not series_id:
                return []
            resp = _req.get(
                "https://api.cricapi.com/v1/series_points",
                params={"apikey": CONFIG.api.cric_api_key, "id": series_id},
                timeout=1.5,
            )
            pts_data = resp.json()
            if pts_data.get("status") != "success":
                return []
            rows = pts_data.get("data", [])
            if not rows:
                return []
            def pts(row: dict) -> int:
                return row.get("wins", 0) * 2 + row.get("nr", 0)
            winner_row = max(rows, key=pts)
            winner_name = winner_row.get("teamname", winner_row.get("shortname", "Unknown"))
            winner_pts = pts(winner_row)
            text = (
                f"{winner_name} won {series_name} finishing top of the points table "
                f"with {winner_pts} points ({winner_row.get('wins', 0)} wins, "
                f"{winner_row.get('loss', 0)} losses)."
            )
            self._log.debug(f"  CricAPI points-table winner: {winner_name} for {series_name}")
            return [self._make_evidence(text, "CricAPI (standings)", 0.82)]
        except Exception as exc:
            self._log.warning(f"  CricAPI winner from points table failed: {exc}")
            return []

    def _cricket_points_table_search(self, query: str, query_result: Optional[QueryResult] = None) -> List[Evidence]:
        """Fetch points table / standings for a named cricket competition (IPL, WPL, etc.)."""
        subject = ""
        if query_result:
            linked = query_result.linked_entities or {}
            subject = (linked.get("competition_subject") or linked.get("subject") or "").strip()
        if not subject:
            # Fall back: extract first all-caps token or known competition names from query
            for token in query.split():
                if token.upper() == token and len(token) >= 2:
                    subject = token
                    break
            if not subject:
                subject = "IPL"

        try:
            import requests as _req
            # Step 1 – find the series (tight timeout — no retry, lives in a 3s per-agent budget)
            resp = _req.get(
                "https://api.cricapi.com/v1/series",
                params={"apikey": CONFIG.api.cric_api_key, "offset": 0, "search": subject},
                timeout=1.5,
            )
            data = resp.json()
            if data.get("status") != "success":
                return []
            series = data.get("data", [])
            if not series:
                return []
            best = max(series, key=self._cricket_series_score)
            series_id = best.get("id")
            series_name = best.get("name", subject.upper())
            if not series_id:
                return []

            # Step 2 – fetch points table
            resp = _req.get(
                "https://api.cricapi.com/v1/series_points",
                params={"apikey": CONFIG.api.cric_api_key, "id": series_id},
                timeout=1.5,
            )
            pts_data = resp.json()
            if pts_data.get("status") != "success":
                return []
            rows = pts_data.get("data", [])
            if not rows:
                return [self._make_evidence(
                    f"[NO_RESULT] Points table for {series_name} not available yet.",
                    "CricAPI", 0.70
                )]

            # Calculate points (2 per win, 1 per no-result) and sort
            def pts(row: dict) -> int:
                return row.get("wins", 0) * 2 + row.get("nr", 0)

            rows_sorted = sorted(rows, key=pts, reverse=True)
            lines = [f"{series_name} Points Table:"]
            for i, row in enumerate(rows_sorted, 1):
                name = row.get("shortname") or row.get("teamname", "?")
                m, w, l, nr = row.get("matches", 0), row.get("wins", 0), row.get("loss", 0), row.get("nr", 0)
                p = pts(row)
                lines.append(f"{i}. {name}: {p} pts ({m} M, {w} W, {l} L, {nr} NR)")
            text = " | ".join(lines)
            self._log.debug(f"  CricAPI points table: {len(rows_sorted)} teams for {series_name}")
            return [self._make_evidence(text, "CricAPI (standings)", 0.88)]

        except Exception as exc:
            self._log.warning(f"  CricAPI points table failed: {exc}")
            return []

    def _cricket_series_matches(self, subject: str) -> List[dict]:
        """Use series -> series_info for competition-specific result queries like IPL."""
        if not subject:
            return []
        try:
            resp = request_with_retries(
                "GET",
                "https://api.cricapi.com/v1/series",
                params={
                    "apikey": CONFIG.api.cric_api_key,
                    "offset": 0,
                    "search": subject,
                },
                request_name="CricAPI series",
                timeout=2.5,
                request_logger=self._log,
            )
            data = resp.json()
            if data.get("status") != "success":
                return []
            series = data.get("data", [])
            if not series:
                return []
            best = max(series, key=self._cricket_series_score)
            series_id = best.get("id")
            if not series_id:
                return []
            resp = request_with_retries(
                "GET",
                "https://api.cricapi.com/v1/series_info",
                params={
                    "apikey": CONFIG.api.cric_api_key,
                    "offset": 0,
                    "id": series_id,
                },
                request_name="CricAPI series_info",
                timeout=2.5,
                request_logger=self._log,
            )
            info = resp.json()
            if info.get("status") != "success":
                return []
            return info.get("data", {}).get("matchList", [])
        except Exception as exc:
            self._log.warning(f"  CricAPI series lookup failed: {exc}")
            return []

    def _cricket_recent_matches(self, subject: str) -> List[dict]:
        """Use CricAPI matches feed for team-specific recent results when no series path exists."""
        try:
            resp = request_with_retries(
                "GET",
                "https://api.cricapi.com/v1/matches",
                params={
                    "apikey": CONFIG.api.cric_api_key,
                    "offset": 0,
                },
                request_name="CricAPI matches",
                timeout=2.5,
                request_logger=self._log,
            )
            data = resp.json()
            if data.get("status") != "success":
                return []
            matches = data.get("data", [])
            return self._recent_completed_cricket_matches(matches, subject)
        except Exception as exc:
            self._log.warning(f"  CricAPI matches lookup failed: {exc}")
            return []

    def _recent_completed_cricket_matches(self, matches: List[dict], subject: str = "") -> List[dict]:
        """Filter to completed matches and sort newest first."""
        subject_key = (subject or "").lower().strip()
        completed = [m for m in matches if self._cricket_match_is_completed(m)]
        if subject_key:
            completed = [
                m for m in completed
                if self._cricket_match_matches_subject(m, subject_key)
            ]
        completed = [m for m in completed if self._cricket_match_has_decisive_result(m)]
        completed.sort(key=self._cricket_match_sort_key, reverse=True)
        return completed

    def _cricket_match_is_live(self, match: dict) -> bool:
        status = (match.get("status", "") or "").lower()
        if match.get("matchEnded", False):
            return False
        if not match.get("matchStarted", False):
            return False
        return not any(sig in status for sig in ("won", "ended", "complete", "completed", "result", "starts at"))

    def _cricket_match_is_completed(self, match: dict) -> bool:
        status = (match.get("status", "") or "").lower()
        return bool(match.get("matchEnded", False) or any(sig in status for sig in ("won", "ended", "result", "tie", "draw", "no result")))

    def _cricket_match_has_decisive_result(self, match: dict) -> bool:
        status = (match.get("status", "") or "").lower()
        # Winner queries need a real match outcome, not just schedule placeholders.
        return any(sig in status for sig in (" won", "won ", "won by", "draw", "tie", "no result"))

    def _cricket_match_matches_subject(self, match: dict, subject: str) -> bool:
        searchable = " ".join(
            filter(
                None,
                [
                    match.get("name", ""),
                    match.get("status", ""),
                    " ".join(match.get("teams", []) or []),
                    " ".join((ti.get("name", "") or "") for ti in (match.get("teamInfo") or [])),
                    match.get("series", ""),
                ],
            )
        ).lower()
        normalised_subject = self._normalise_cricket_search_subject(subject)
        return normalised_subject in searchable

    def _normalise_cricket_search_subject(self, subject: str) -> str:
        normalised = re.sub(r"\b(?:the|a|an)\b", "", (subject or "").lower())
        normalised = re.sub(r"\s+", " ", normalised).strip()
        cricket_aliases = {
            "ipl": "indian premier league",
        }
        return cricket_aliases.get(normalised, normalised)

    def _cricket_series_score(self, series: dict) -> tuple[int, str]:
        name = (series.get("name", "") or "").lower()
        start = series.get("startDate", "") or ""
        # Prefer canonical competitions like IPL over loosely matching items, then newest start date.
        return (
            int("indian premier league" in name or "(ipl)" in name or "ipl" in name),
            start,
        )

    def _cricket_match_sort_key(self, match: dict) -> str:
        return (
            match.get("dateTimeGMT")
            or match.get("date")
            or ""
        )

    def _format_cricket_result(self, match: dict) -> str:
        name = match.get("name", "Unknown cricket match")
        status = match.get("status", "Result unavailable")
        date_str = (match.get("dateTimeGMT") or match.get("date") or "")[:10]
        score = match.get("score", []) or []
        score_str = " | ".join(
            f"{s.get('inning','')}: {s.get('r',0)}/{s.get('w',0)} ({s.get('o',0)} ov)"
            for s in score
        ) if score else "Score not available"
        return f"{name}: {score_str}. Status: {status}. Date: {date_str}."

    # ------------------------------------------------------------------
    # News — GNews or NewsAPI
    # ------------------------------------------------------------------

    # Generic phrases that give GNews nothing useful to search on
    _GENERIC_NEWS_PHRASES = {
        "what is the latest news", "what is the news", "what is the",
        "what are the", "what happened", "what is happening",
        "latest news", "news today", "current news", "recent news",
        "today news", "news update", "breaking news", "top news",
        "today", "latest", "current", "recent", "news",
        "what is", "what are", "tell me", "show me", "give me",
    }

    @staticmethod
    def _entity_specificity_rank(entity: str) -> int:
        """Rank entities by structural type, not by content. Higher = more specific."""
        if " " in entity and re.search(r"[A-Z]", entity):
            return 5  # Multi-word proper noun (OpenAI, New York Times)
        if re.search(r"[A-Z][a-z]+[A-Z]", entity):
            return 4  # CamelCase brand (OpenAI, GitHub)
        if re.fullmatch(r"[A-Z]{2,5}", entity):
            return 3  # Acronym (IPO, NASA, AI)
        if re.fullmatch(r"[A-Z][a-z]{3,}", entity):
            return 2  # Single proper noun (India, Tesla)
        return 1

    def _enrich_news_query(self, query: str, query_result: QueryResult) -> Optional[str]:
        """
        Build a specific GNews search term from query entities.
        Returns None if the query is too generic (no useful entities).
        """
        q_lower = query.lower().strip()

        # Strip generic filler phrases to see if anything topic-specific remains
        for phrase in self._GENERIC_NEWS_PHRASES:
            q_lower = q_lower.replace(phrase, "").strip()

        # Use entities extracted by QueryUnderstanding if available
        # Filter out stop-word entities like "What", "Who", "Today"
        # NOTE: len >= 2 (not > 2) so short but meaningful acronyms like "AI", "EU"
        # are kept — "AI" has length 2 and is the only useful topic signal for
        # "latest AI news" queries.
        _STOPWORDS = {"what", "who", "where", "when", "how", "why",
                      "today", "now", "latest", "current", "recent", "live"}
        useful_entities = [
            e for e in query_result.entities
            if e.lower() not in _STOPWORDS
            and len(e) >= 2
            and not e.lower().startswith(("what", "who", "where", "when", "how", "why"))
        ]

        # Prefer structurally linked subject entity over raw entity list
        linked_subject = (query_result.linked_entities or {}).get("subject", "")
        if linked_subject and len(linked_subject) > 2 and linked_subject.lower() not in _STOPWORDS:
            if query_result.time_sensitive == "current":
                return f"{linked_subject} today"
            return linked_subject

        if useful_entities:
            # Rank by entity structural type (multi-word > CamelCase > acronym > proper noun)
            # then by length — never by content keywords
            useful_entities.sort(key=lambda e: (-self._entity_specificity_rank(e), -len(e)))
            if query_result.time_sensitive == "current":
                return f"{useful_entities[0]} today"
            return useful_entities[0]
        elif q_lower and len(q_lower) >= 2:
            # Strip punctuation from remaining text before using
            cleaned = re.sub(r"[^a-z0-9\s]", "", q_lower).strip()
            if cleaned and len(cleaned) >= 2:
                return cleaned
        else:
            # Truly generic — no useful topic to search
            return None

    def _rank_news_articles(self, articles: List[dict], target_query: str, enriched: str) -> List[dict]:
        """
        Keep news results that are semantically close to the requested topic so
        country/topic queries do not degrade into generic headlines.
        """
        ranked: List[tuple[float, dict]] = []
        target_text = f"{target_query} {enriched}".strip()
        enriched_lower = (enriched or "").lower()
        for article in articles:
            title = article.get("title", "") or ""
            desc = article.get("description", "") or ""
            text = f"{title}. {desc}".strip()
            if not text:
                continue
            relevance = semantic_similarity(target_text[:240], text[:240])
            if enriched_lower and enriched_lower in text.lower():
                relevance += 0.08
            ranked.append((relevance, article))
        ranked.sort(key=lambda item: item[0], reverse=True)
        filtered = [article for score, article in ranked if score >= 0.24][:3]
        return filtered or [article for _, article in ranked[:2]]

    def _news_search(self, query: str, query_result: Optional[QueryResult] = None) -> List[Evidence]:
        """
        Fetch latest news from GNews (preferred) or NewsAPI.
        - GNews works best with a specific topic → enrich query with entities
        - For generic 'latest news' queries → use NewsAPI top-headlines endpoint
        """
        return self._news_direct_evidence(query, query_result)

    def _news_direct_evidence(self, query: str, query_result: Optional[QueryResult] = None) -> List[Evidence]:
        """
        Structured news evidence aggregator for the direct-tool path.
        Returns all successful provider outputs so the truth engine can compare them.
        """
        enriched = self._enrich_news_query(query, query_result) if query_result else None
        is_generic = enriched is None
        evidence: List[Evidence] = []

        # Try GNews first — only when we have a specific topic
        if CONFIG.api.gnews_api_key and not is_generic:
            try:
                encoded = urllib.parse.quote(enriched)
                url = (
                    f"https://gnews.io/api/v4/search"
                    f"?q={encoded}"
                    f"&lang=en&max=3"
                    f"&apikey={CONFIG.api.gnews_api_key}"
                )
                resp = request_with_retries(
                    "GET",
                    url,
                    request_name="GNews",
                    timeout=2.5,
                    request_logger=self._log,
                )
                data = resp.json()
                articles = data.get("articles", [])
                if articles:
                    articles = self._rank_news_articles(
                        articles,
                        query_result.canonical_query if query_result else query,
                        enriched,
                    )
                    texts = [
                        f"{a.get('title','')}: {a.get('description','')}"
                        for a in articles if a.get("title")
                    ]
                    text = " | ".join(texts)
                    self._log.debug(f"  GNews: {len(articles)} article(s) for topic '{enriched}'")
                    evidence.append(self._make_evidence(text, "GNews (live)", 0.78))
                else:
                    self._log.debug(f"  GNews: 0 results for '{enriched}', trying NewsAPI")
            except Exception as exc:
                self._log.warning(f"  GNews failed: {exc}")

        # NewsAPI fallback — use top-headlines for generic queries, search for specific ones
        if CONFIG.api.newsapi_key:
            try:
                if is_generic:
                    # Generic query → top headlines endpoint (no q param needed)
                    url = (
                        f"https://newsapi.org/v2/top-headlines"
                        f"?language=en&pageSize=3"
                        f"&apiKey={CONFIG.api.newsapi_key}"
                    )
                    self._log.debug("  NewsAPI: using top-headlines for generic query")
                else:
                    encoded = urllib.parse.quote(enriched)
                    url = (
                        f"https://newsapi.org/v2/everything"
                        f"?q={encoded}&sortBy=publishedAt&pageSize=3"
                        f"&apiKey={CONFIG.api.newsapi_key}"
                    )
                resp = request_with_retries(
                    "GET",
                    url,
                    request_name="NewsAPI",
                    timeout=2.5,
                    request_logger=self._log,
                )
                data = resp.json()
                articles = data.get("articles", [])
                if articles:
                    articles = self._rank_news_articles(
                        articles,
                        query_result.canonical_query if query_result else query,
                        enriched or query,
                    )
                    texts = [
                        f"{a.get('title','')}: {a.get('description','')}"
                        for a in articles if a.get("title")
                    ]
                    text = " | ".join(texts)
                    self._log.debug(f"  NewsAPI: {len(articles)} article(s)")
                    evidence.append(self._make_evidence(text, "NewsAPI (live)", 0.76))
            except Exception as exc:
                self._log.warning(f"  NewsAPI failed: {exc}")

        return self._dedupe_evidence(evidence)

    # ------------------------------------------------------------------
    # Tavily — primary general search (built for AI, free 1000/month)
    # ------------------------------------------------------------------

    def _tavily_search(self, query: str) -> List[Evidence]:
        """
        Tavily Search API — built specifically for AI agents.
        Free tier: 1000 calls/month, no credit card needed.
        Returns clean pre-processed results, ideal for LLM consumption.
        Signup: app.tavily.com
        """
        try:
            from tavily import TavilyClient
            client  = TavilyClient(CONFIG.api.tavily_api_key)
            resp    = client.search(query=query, search_depth="basic", max_results=3)
            results = resp.get("results", [])

            evidence = []
            for r in results:
                title   = r.get("title", "")
                content = r.get("content", "")
                url_    = r.get("url", "Tavily")
                text    = f"{title}: {content}".strip(": ")
                if text:
                    evidence.append(self._make_evidence(text, url_, 0.74))

            if evidence:
                self._log.debug(f"  Tavily: returned {len(evidence)} result(s)")
            else:
                self._log.debug("  Tavily: no usable results")
            return evidence

        except ImportError:
            self._log.warning("  Tavily: library not installed — run: pip install tavily-python")
            return []
        except Exception as exc:
            self._log.warning(f"  Tavily search failed ({exc}), trying next fallback")
            return []

    # ------------------------------------------------------------------
    # Brave Search — secondary general search
    # ------------------------------------------------------------------

    def _brave_search(self, query: str) -> List[Evidence]:
        """
        Brave Search API — official, structured, no CAPTCHA or blocking.
        Free tier: 2000 calls/month.
        Signup: api.search.brave.com
        """
        try:
            encoded = urllib.parse.quote(query)
            url = (
                f"https://api.search.brave.com/res/v1/web/search"
                f"?q={encoded}&count=3&text_decorations=false&search_lang=en"
            )
            headers = {
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": CONFIG.api.brave_search_key,
            }
            resp = request_with_retries(
                "GET",
                url,
                headers=headers,
                request_name="Brave Search",
                timeout=2.5,
                request_logger=self._log,
            )

            if resp.status_code == 401:
                self._log.warning("  Brave Search: invalid API key, falling back to DDG")
                return []
            if resp.status_code == 429:
                self._log.warning("  Brave Search: rate limit hit, falling back to DDG")
                return []

            data = resp.json()
            results = data.get("web", {}).get("results", [])

            evidence = []
            for r in results:
                title       = r.get("title", "")
                description = r.get("description", "")
                url_        = r.get("url", "Brave Search")
                text        = f"{title}: {description}".strip(": ")
                if text:
                    cleaned = self._clean_snippet(text)
                    evidence.append(self._make_evidence(cleaned, url_, 0.72))

            if evidence:
                self._log.debug(f"  Brave: returned {len(evidence)} result(s)")
            else:
                self._log.debug("  Brave: no usable results")
            return evidence

        except Exception as exc:
            self._log.warning(f"  Brave search failed ({exc}), falling back to DDG")
            return []

    # ------------------------------------------------------------------
    # DuckDuckGo — last resort fallback
    # ------------------------------------------------------------------

    def _ddg_search(self, query: str) -> List[Evidence]:
        try:
            evidence = []
            encoded = urllib.parse.quote(query)
            url = f"https://html.duckduckgo.com/html/?q={encoded}"
            headers = {"User-Agent": "VOLTA/1.0 (research project)"}
            resp = request_with_retries(
                "GET",
                url,
                headers=headers,
                request_name="DuckDuckGo HTML",
                timeout=2.5,
                request_logger=self._log,
            )
            html_body = resp.text

            pattern = re.compile(
                r'<a[^>]*class="result__a"[^>]*href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>.*?'
                r'<a[^>]*class="result__snippet"[^>]*>(?P<snippet>.*?)</a>',
                re.IGNORECASE | re.DOTALL,
            )
            for match in pattern.finditer(html_body):
                href = html.unescape(match.group("href"))
                title = self._clean_snippet(re.sub(r"<[^>]+>", " ", html.unescape(match.group("title"))))
                snippet = self._clean_snippet(re.sub(r"<[^>]+>", " ", html.unescape(match.group("snippet"))))
                text = f"{title}: {snippet}".strip(": ")
                if text and href:
                    evidence.append(self._make_evidence(text, href, 0.65))
                if len(evidence) >= 3:
                    break

            if evidence:
                self._log.debug(f"  DDG: returned {len(evidence)} result(s)")
            else:
                self._log.debug("  DDG: no usable results")
            return evidence

        except Exception as exc:
            self._log.warning(f"  DDG search failed ({exc}), no results")
            return []

    # ------------------------------------------------------------------
    # Text cleaning
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_snippet(text: str) -> str:
        """Fix merged words from stripped HTML (e.g. 'programminglanguage' → 'programming language')."""
        # Insert space at lowercase→uppercase boundary
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
        # Insert space between letter and digit
        text = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", text)
        # Drop tokens longer than 30 chars (still-merged HTML junk)
        tokens = text.split()
        tokens = [t for t in tokens if len(t) <= 30]
        return " ".join(tokens)
