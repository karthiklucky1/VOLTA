"""
Query Understanding Layer
─────────────────────────
Transforms a raw user query into a structured QueryResult that every
downstream layer consumes. The understanding stack is intentionally hybrid:

  - semantic prototype classification for domain / relation / target detection
  - lightweight entity linking for structured APIs
  - deterministic rules for time scope, verifiability, and safety-critical flow

Steps
1. Normalise text
2. Intent classification   → factual | opinion | multi_hop | creative
3. Time-sensitivity        → current | static | unknown
4. Named entity extraction → placeholder NER (keyword matching)
5. Entity linking          → canonical form mapping
6. Fact-type classification → one of seven VOLTA fact-type labels
"""

from __future__ import annotations

import difflib
import re
import time as _time
from typing import Dict, List, Tuple

from utils.models import QueryResult
from utils.helpers import keyword_overlap_score, normalise_query
from utils.embeddings import backend as embedding_backend, embed, embed_batch, cosine
from utils.logging import get_logger

logger = get_logger("query.understanding")


class _PrototypeClassifier:
    """
    Lightweight semantic classifier over labeled example queries.
    Uses the active local embedding backend when available and degrades
    cleanly to the rule-based path when embeddings are still on mock.
    """

    def __init__(self, examples: Dict[str, List[str]]) -> None:
        self._examples = examples
        self._vectors: Dict[str, List[List[float]]] = {}
        if embedding_backend() == "mock":
            return

        labels: List[str] = []
        texts: List[str] = []
        for label, sample_queries in examples.items():
            for sample in sample_queries:
                labels.append(label)
                texts.append(sample)

        try:
            vectors = embed_batch(texts)
        except Exception as exc:
            logger.warning(f"Semantic prototype initialisation failed; falling back to rules: {exc}")
            self._vectors = {}
            return

        for label, vector in zip(labels, vectors):
            self._vectors.setdefault(label, []).append(vector)

    def classify(self, text: str) -> Tuple[str, float, float]:
        if not text:
            return "unknown", 0.0, 0.0

        if self._vectors:
            try:
                query_vec = embed(text)
            except Exception as exc:
                logger.debug(f"Semantic prototype lookup failed: {exc}")
                query_vec = None
        else:
            query_vec = None

        best_label = "unknown"
        best_score = -1.0
        second_best = -1.0

        for label, samples in self._examples.items():
            if query_vec is not None and label in self._vectors:
                score = max(cosine(query_vec, vector) for vector in self._vectors[label])
            else:
                score = max(self._fallback_similarity(text, sample) for sample in samples)
            if score > best_score:
                second_best = best_score
                best_score = score
                best_label = label
            elif score > second_best:
                second_best = score

        margin = best_score - max(second_best, 0.0)
        return best_label, max(best_score, 0.0), max(margin, 0.0)

    @staticmethod
    def _fallback_similarity(text_a: str, text_b: str) -> float:
        query_a = normalise_query(text_a)
        query_b = normalise_query(text_b)
        lexical = keyword_overlap_score(query_a, query_b)
        sequence = difflib.SequenceMatcher(a=query_a, b=query_b).ratio()
        return 0.65 * lexical + 0.35 * sequence


# ---------------------------------------------------------------------------
# Static knowledge bases (stand-in for real NLP models)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# QueryProfile v2 — domain, risk_level, user_goal lookup tables
# ---------------------------------------------------------------------------

# Maps fact_type → broader domain label used by the strategy router
_FACT_TYPE_TO_DOMAIN: Dict[str, str] = {
    "market":      "finance",
    "sports":      "sports",
    "sports_live": "sports",
    "news_live":   "news",
    "historical":  "general",
    "scientific":  "science",
    "political":   "politics",
    "technology":  "tech",
    "coding":      "coding",
    "personal":    "health",
    "opinion":     "general",
}

# Signals that raise risk_level to HIGH — user is about to make a real decision
_HIGH_RISK_SIGNALS: List[str] = [
    # Financial decisions
    "should i invest", "should i buy", "should i sell", "worth investing",
    "is it safe to invest", "good investment", "put my money",
    "financial advice", "is this stock", "buy or sell",
    # Health / medical
    "should i take", "safe to take", "is this medication", "dosage for",
    "medical advice", "is it safe to", "symptoms of", "do i have",
    "should i see a doctor", "is this normal",
    # Job / legal legitimacy — partial keywords (not full phrases)
    "job legit", "company legit", "is this a scam", "is a scam",
    "is this real", "is this fake", "legit job", "legit offer",
    "legal advice", "is it legal", "can i be sued", "is this contract",
]

# Finance signals used to override domain when fact_type misclassifies
_FINANCE_DOMAIN_SIGNALS: List[str] = [
    "invest", "stock", "share", "crypto", "bitcoin", "etf", "fund",
    "portfolio", "dividend", "nasdaq", "s&p", "market cap", "ipo",
    "trading", "buy or sell", "financial",
]

# Signals that raise risk_level to MEDIUM (not as critical but needs verification)
_MEDIUM_RISK_SIGNALS: List[str] = [
    "stock price", "market", "crypto", "bitcoin", "interest rate",
    "inflation", "election", "breaking news", "latest news",
    "official", "government", "law", "policy", "regulation",
]

# Signals that point to user_goal = DECIDE
_DECIDE_SIGNALS: List[str] = [
    "should i", "should we", "is it worth", "worth buying", "worth it",
    "help me decide", "help me choose", "best option", "which one",
    "is this legit", "is this safe", "is this a scam", "can i trust",
    "recommend", "what should i", "would you recommend",
]

# Signals that point to user_goal = COMPARE
_COMPARE_SIGNALS: List[str] = [
    " vs ", " versus ", "difference between", "compare", "comparison",
    "better than", "which is better", "pros and cons", "advantages",
    "disadvantages", "tradeoff", "trade-off",
]

# Signals that point to user_goal = DEBUG
_DEBUG_SIGNALS: List[str] = [
    "error", "not working", "fix", "debug", "issue", "problem with",
    "exception", "traceback", "fails", "failing", "broken", "crash",
    "why is my", "why isn't", "why doesn't", "how to fix",
]

# --- Intent signals --------------------------------------------------------

_OPINION_SIGNALS = {
    "best", "worst", "should", "better", "opinion", "think",
    "feel", "believe", "recommend", "suggest", "prefer",
    "worth", "overrated", "underrated",
}

_MULTI_HOP_SIGNALS = {
    "who founded", "what caused", "why did", "how did", "which led",
    "relationship between", "connection between", "because of",
    "resulted in", "due to",
}

_CREATIVE_SIGNALS = {
    "write", "compose", "create", "creative", "generate", "poem", "story",
    "essay", "script", "lyrics", "imagine", "fiction", "brainstorm",
    "haiku", "slogan", "tagline", "joke", "riddle", "rhyme",
}

_REASONING_SIGNALS = {
    "difference between", "compare", "tradeoff", "why does", "why is",
    "how does", "how can", "explain", "calculate", "solve", "estimate",
}

# --- Time-sensitivity signals ---------------------------------------------

_CURRENT_SIGNALS = {
    "current", "now", "today", "latest", "recent", "right now",
    "this year", "this week", "this month", "live", "ongoing",
    "2024", "2025", "2026",
}

# Drop generic question words / role nouns so retrieval focuses on real entities.
_ENTITY_STOPWORDS = {
    "what", "who", "when", "where", "why", "how", "which",
    "current", "latest", "recent", "today", "now", "this", "that",
    "ceo", "cfo", "cto", "coo", "president", "prime minister",
    "capital", "price", "news", "score", "match", "stock",
    "give", "write", "tell", "create", "compose", "generate", "compare",
    "explain", "show", "list",
}

# Economic measure terms that look like entities (all-caps acronyms or familiar nouns)
# but are predicates/measures, not the subject we want to retrieve.
# "What is the GDP of Liechtenstein?" → subject=Liechtenstein, not GDP.
# These are checked BEFORE the generic "preserve short acronym" rule so that
# GDP/CPI/PPP are not preserved just because they are ≤5 uppercase letters.
_ECONOMIC_MEASURE_TERMS = frozenset({
    # Acronyms
    "GDP", "GNP", "GNI", "CPI", "PPI", "PMI", "PPP", "HDI",
    "FDI", "M1", "M2", "M3", "IMF", "WTO",
    # Phrase fragments that regex may surface as tokens
    "gdp", "gnp", "cpi", "ppi",
    "inflation", "deflation", "unemployment", "employment",
    "recession", "deficit", "surplus", "debt", "revenue",
    "forex", "currency",
})

_STATIC_SIGNALS = {
    "who was", "when did", "what was", "where was", "history of",
    "founded", "invented", "born", "died", "ancient", "historical",
    "century", "war of", "battle of",
}

# --- Entity patterns (placeholder NER) ------------------------------------

_ENTITY_PATTERNS: List[Tuple[str, str]] = [
    # (regex pattern, canonical label type)
    # Keep numbered events together so retrieval can hit the exact article.
    (r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\s+(?:\d+|[IVX]+))\b", "EVENT"),
    (r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b",              "PERSON"),
    (r"\b(GPT-\d+|Claude \d+|Gemini \w+|LLaMA \w+)\b", "AI_MODEL"),
    (r"\b([A-Z]{2,}(?:\s+[A-Z]{2,})*)\b",            "ACRONYM"),
    # CamelCase / mixed-case proper nouns (e.g. OpenAI, GitHub, JavaScript)
    (r"\b([A-Z][a-z]+[A-Z]\w*)\b",                  "PROPER_CAMEL"),
    # Single-word capitalised proper nouns (countries, cities, companies)
    # at least 4 chars to avoid sentence-start false positives
    (r"\b([A-Z][a-z]{3,})\b",                        "PROPER_NOUN"),
    (r"\b(\d{4})\b",                                  "YEAR"),
]

# Canonical name mapping (entity linking)
_CANONICAL_MAP: Dict[str, str] = {
    "us": "United States",
    "usa": "United States",
    "uk": "United Kingdom",
    "ww2": "World War II",
    "world war 2": "World War II",
    "world war ii": "World War II",
    "gpt4": "GPT-4",
    "chatgpt": "ChatGPT",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "elon": "Elon Musk",
    "biden": "Joe Biden",
    "trump": "Donald Trump",
}

# --- Fact-type keyword mapping -------------------------------------------

_FACT_TYPE_SIGNALS: Dict[str, set] = {
    "political":   {"president", "prime minister", "government", "election",
                    "senator", "congress", "parliament", "policy", "vote",
                    "law", "legislation", "political", "democrat", "republican"},
    "sports":      {"team", "player", "game", "match", "score", "league",
                    "championship", "tournament", "season", "goal", "mvp",
                    "nba", "nfl", "fifa", "olympics", "athlete"},
    "sports_live": {
                    # Generic live/result signals
                    "live score", "current score", "live match", "playing now",
                    "match live", "scorecard live", "who won", "won the last",
                    "won the latest", "game result", "match result", "last game",
                    "latest game", "recent game", "last match", "recent match",
                    "final score",
                    # Cricket
                    "live ipl", "ball by ball", "live cricket", "batting",
                    "bowling", "wicket", "over", "run rate", "ipl live", "scorecard",
                    # Baseball / MLB
                    "red sox", "yankees", "dodgers", "cubs", "astros", "mlb game",
                    "world series", "baseball score", "baseball game",
                    # Basketball / NBA
                    "nba game", "nba score", "lakers game", "celtics game",
                    "basketball score", "basketball game",
                    # NFL / American Football
                    "nfl game", "nfl score", "football game", "super bowl score",
                    "touchdown", "nfl result",
                    # NHL / Hockey
                    "nhl game", "nhl score", "hockey game", "hockey score",
                    # Soccer
                    "premier league score", "premier league result", "premier league results",
                    "premier league", "champions league score", "champions league result",
                    "la liga", "bundesliga", "serie a", "ligue 1",
                    "soccer score", "soccer game", "football score",
                    },
    "market":      {"stock", "price", "market", "crypto", "bitcoin", "share",
                    "trading", "ipo", "nasdaq", "s&p", "fund", "etf",
                    "inflation", "gdp", "economy", "revenue",
                    "ceo", "founder", "executive", "company", "startup",
                    "outlook", "forecast", "valuation", "earnings"},
    "news_live":   {"breaking news", "latest news", "news today", "what happened",
                    "just announced", "today news", "headline", "current news",
                    "recent news", "news update"},
    "scientific":  {"study", "research", "experiment", "theory", "evidence",
                    "species", "planet", "climate", "vaccine", "genome",
                    "particle", "quantum", "discovery", "published",
                    "composition", "matter", "physics", "chemistry",
                    "biology", "astronomy", "dark matter", "wimp"},
    "historical":  {"history", "ancient", "century", "war", "battle",
                    "empire", "dynasty", "founded", "revolution", "treaty",
                    "invention", "discovery of", "first ever",
                    "capital", "capital of"},
    "technology":  {"software", "hardware", "ai", "model", "algorithm",
                    "framework", "api", "language model", "neural", "llm",
                    "chip", "gpu", "release", "version", "update"},
    "coding":      {"code", "program", "function", "error", "bug", "debug",
                    "python", "javascript", "java", "c++", "sql", "html",
                    "css", "react", "django", "flask", "node", "typescript",
                    "how to write", "how to implement", "syntax", "library",
                    "package", "import", "class", "method", "array", "loop",
                    "recursion", "compile", "runtime", "exception", "traceback",
                    "reverse", "sort", "string", "integer", "variable"},
    "personal":    {"diet", "meal plan", "nutrition", "workout", "exercise",
                    "fitness", "weight loss", "sleep", "mental health",
                    "anxiety", "depression", "career advice", "job advice",
                    "should i", "my health", "personal advice",
                    "help me decide", "what should i do", "for my health",
                    "my diet", "my weight", "my fitness",
                    "calories", "calorie", "protein", "hydration", "water intake",
                    "foods high", "high in protein", "foods that", "eat per day",
                    "drink daily", "drink per day"},
    "opinion":     {"best", "worst", "should", "recommend", "better",
                    "opinion", "think", "feel", "believe", "prefer"},
}


# Coding verbs that override creative signals — "write a function" is code, not art.
_CODING_VERB_OVERRIDES = {
    "function", "implement", "algorithm", "class", "method",
    "snippet", "script that", "program that", "code that",
}

_SPORTS_DYNAMIC_SIGNALS = {
    "live", "current", "today", "last", "won", "score", "scores",
    "result", "results", "match", "ipl", "scorecard",
    # Cross-sport dynamic signals
    "game", "series", "final", "playoffs", "championship",
}

# Known team names that are strong signals for sports_live fact_type
_KNOWN_SPORTS_TEAMS = {
    # MLB
    "red sox", "yankees", "dodgers", "cubs", "cardinals", "astros", "giants",
    "mets", "braves", "phillies", "padres", "mariners", "rangers", "tigers",
    "royals", "brewers", "twins", "white sox", "guardians", "rays", "orioles",
    "pirates", "rockies", "diamondbacks", "athletics", "blue jays",
    # NBA
    "lakers", "celtics", "warriors", "bulls", "heat", "nets", "knicks",
    "sixers", "bucks", "suns", "nuggets", "clippers", "raptors", "mavericks",
    "spurs", "rockets", "thunder", "jazz", "pelicans", "hawks", "hornets",
    "wizards", "pacers", "pistons", "cavaliers", "timberwolves", "blazers",
    "grizzlies", "magic",
    # NFL
    "patriots", "cowboys", "packers", "steelers", "ravens", "chiefs",
    "eagles", "49ers", "seahawks", "rams", "bears", "jets", "bills",
    "dolphins", "broncos", "raiders", "chargers", "colts", "titans",
    "jaguars", "texans", "falcons", "saints", "panthers", "buccaneers",
    "lions", "vikings", "bengals", "browns",
    # NHL
    "bruins", "canadiens", "maple leafs", "blackhawks", "red wings",
    "penguins", "capitals", "lightning", "oilers", "flames", "canucks",
    "senators", "sabres", "flyers", "devils", "islanders", "blues",
    "ducks", "kings", "sharks", "avalanche", "golden knights",
}

_STATE_HINTS = {
    "delhi", "karnataka", "kerala", "tamil nadu", "maharashtra", "gujarat",
    "uttar pradesh", "west bengal", "bihar", "assam", "telangana", "punjab",
}

_RELATION_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(stock price|share price|price of|quote|trading at)\b"), "price_quote"),
    (re.compile(r"\b(live score|live scores|current score|scorecard|playing now)\b"), "live_score"),
    (re.compile(r"\b(who won|winner|won the last|won the most recent|last .* match|most recent .* match)\b"), "winner"),
    (re.compile(r"\b(ceo|chief executive(?: officer)?|who runs|who leads|who heads|head of|current head|at the helm|boss of|in charge of)\b"), "org_leader"),
    (re.compile(r"\b(cfo|chief financial officer)\b"), "org_finance_leader"),
    (re.compile(r"\b(founder|founded|who founded|who started|who created|who launched|co-founded)\b"), "org_founder"),
    (re.compile(r"\b(prime minister|premier(?!\s+league)|head of government|president of|chancellor of|pm of)\b"), "head_of_state"),
    (re.compile(r"\bcapital\b"), "capital"),
    (re.compile(r"\b(invented|inventor)\b"), "inventor"),
    (re.compile(r"\b(latest news|breaking news|what happened|news update|headline)\b"), "news_update"),
    (re.compile(r"\b(chemical formula|formula for|molecular formula|chemical composition)\b"), "sci_formula"),
    (re.compile(r"\b(boiling point|boils at)\b"), "sci_boiling_point"),
    (re.compile(r"\b(melting point|melts at|freezing point)\b"), "sci_melting_point"),
    (re.compile(r"\b(atomic number|atomic mass|atomic weight|molecular weight|molar mass)\b"), "sci_atomic_property"),
    (re.compile(r"\b(speed of light|planck.?s constant|gravitational constant|avogadro.?s number)\b"), "sci_physical_constant"),
    (re.compile(r"\b(population of|how many people live in|number of inhabitants)\b"), "demographic_population"),
    # Economic indicator relations — must come after price_quote so "stock price" wins over "GDP".
    # Covers GDP, inflation, unemployment, exchange rate, interest rate, trade balance.
    (re.compile(
        r"\b(gdp|gross domestic product|gdp per capita|per capita (?:income|gdp)|"
        r"national income|inflation rate?|inflation|cpi|consumer price index|"
        r"unemployment rate?|unemployment|jobless rate?|"
        r"exchange rate?|forex rate?|currency rate?|"
        r"interest rate?|central bank rate?|repo rate?|base rate?|"
        r"trade (?:deficit|surplus|balance)|national debt|public debt|budget (?:deficit|surplus))\b",
        re.IGNORECASE,
    ), "economic_indicator"),
]

_RELATION_TO_ANSWER_TYPE = {
    "org_leader": "person",
    "org_finance_leader": "person",
    "chief_minister": "person",
    "head_of_state": "person",
    "org_founder": "person",
    "capital": "place",
    "winner": "team",
    "price_quote": "number",
    "live_score": "number",
    "inventor": "person",
    "news_update": "description",
    "sci_formula": "formula",
    "sci_boiling_point": "measurement",
    "sci_melting_point": "measurement",
    "sci_atomic_property": "measurement",
    "sci_physical_constant": "measurement",
    "demographic_population": "number",
    "economic_indicator": "number",
}

_DIRECT_FACT_RELATIONS = {
    "org_leader",
    "org_finance_leader",
    "chief_minister",
    "head_of_state",
    "org_founder",
    "capital",
    "inventor",
    "price_quote",
    "winner",
    "live_score",
    "news_update",
    "sci_formula", "sci_boiling_point", "sci_melting_point",
    "sci_atomic_property", "sci_physical_constant", "demographic_population",
}

# ---------------------------------------------------------------------------
# New axes: target_variable / verifiability / answer_modality / time_scope
# ---------------------------------------------------------------------------

# Future-tense phrases → time_scope=future (ordered longest-first for greedy match)
_FUTURE_PHRASES: List[str] = [
    "in the next", "over the next", "over the coming",
    "next few weeks", "next few months", "next few days",
    "next week", "next month", "next year", "next quarter",
    "by tomorrow", "by friday", "by monday", "by tuesday",
    "by wednesday", "by thursday", "by saturday", "by sunday",
    "by end of", "by the end of",
    "this weekend", "this quarter",
    "going to be", "going to rise", "going to fall", "going to drop",
    "going to happen", "going to change",
    "will it", "will they", "will he", "will she", "will the",
    "would it", "would they",
    "expected to", "likely to rise", "likely to fall", "likely to drop",
    "likely to go", "likely to be", "likely to happen",
    # Probability questions about outcomes are inherently future-scoped
    "what are the chances", "what are the odds", "chances of",
    "probability of", "odds of", "is it possible that",
]

# Strong single-word future/prediction signals
_FUTURE_SIGNALS_STRONG: set = {
    "forecast", "forecasting", "forecasted",
    "prediction", "predictions", "predict", "predicts",
    "outlook", "projection", "projections",
    "tomorrow",
}

# Analytical signals → verifiability=analytical (causal / reasoning queries)
_ANALYTICAL_PHRASES: List[str] = [
    "why did", "why does", "why is", "why are", "why was", "why were",
    "how did", "how does", "how do", "how is", "how are",
    "what caused", "what causes", "what drives", "what drove",
    "what factors", "what are the factors", "what are the reasons",
    "explain why", "explain how", "explain the",
    "impact of", "effect of", "effects of", "consequence of",
    "reason for", "reason why", "reasons for",
    "analyze", "analyse", "analysis of",
]

# Probability / likelihood framing → answer_modality=probability
_PROBABILITY_PHRASES: List[str] = [
    "likely to", "is it likely", "how likely", "likelihood of",
    "chances of", "what are the chances", "what are the odds",
    "probability of", "probable", "odds of",
    "is it possible", "possibility of",
    "could it", "might it", "might the", "could the",
]

# Explanation framing → answer_modality=explanation
# "why might/could/would" are causal questions even though they contain modal verbs;
# they must appear here (checked before the future+modal probability rule) so that
# "Why might Apple move?" is explanation, not probability.
_EXPLANATION_PHRASES: List[str] = [
    "why did", "why does", "why is", "why are", "why was",
    "why might", "why could", "why would", "why can",
    "how did", "how does", "how do", "how is",
    "explain", "what caused", "what causes", "what drives", "what drove",
    "reason for", "reason why",
    "impact of", "effect of",
]

# Recommendation framing → answer_modality=recommendation
_RECOMMENDATION_PHRASES: List[str] = [
    "should i", "should we", "should he", "should she", "should they",
    "recommend", "recommendation", "advice", "what should i",
    "best option", "which should", "help me decide", "help me choose",
]

# target_variable override keywords (checked after relation_type mapping)
_TARGET_VARIABLE_KEYWORD_MAP: List[tuple] = [
    # (signal_words_set, target_variable_label)
    ({"weather", "temperature", "rain", "snow", "sunny", "cloudy",
      "humidity", "wind", "climate today"}, "weather"),
    ({"population", "inhabitants", "residents", "people live in"}, "population"),
    ({"born", "birthday", "birth date", "birth year", "birth place",
      "birthplace", "how old is", "age of"}, "birth_info"),
    ({"net worth", "worth", "wealth", "billionaire", "how rich"}, "net_worth"),
    ({"height", "how tall", "tall is"}, "height"),
    ({"definition", "meaning of", "define", "what does", "what is a ",
      "what are"}, "definition"),
]

# relation_type → target_variable (fast lookup used in _classify_target_variable)
_RELATION_TO_TARGET_VARIABLE: dict = {
    "org_leader":       "ceo",
    "org_finance_leader": "cfo",
    "chief_minister":   "chief_minister",
    "head_of_state":    "head_of_state",
    "org_founder":      "founder",
    "capital":          "capital",
    "winner":           "match_winner",
    "live_score":       "live_score",
    "price_quote":      "stock_price",
    "news_update":      "news",
    "inventor":         "inventor",
    "sci_formula": "chemical_formula",
    "sci_boiling_point": "boiling_point",
    "sci_melting_point": "melting_point",
    "sci_atomic_property": "atomic_property",
    "sci_physical_constant": "physical_constant",
    "demographic_population": "population",
    "economic_indicator": "economic_indicator",
}

_COMPOSITIONAL_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\b(company|person|organization|organisation|country|city|state|team)\s+that\b"),
    re.compile(r"\b(company|person|organization|organisation|country|city|state|team)\s+which\b"),
    re.compile(r"\bof the (company|person|organization|organisation|country|city|state|team) that\b"),
    re.compile(r"\bthat\s+(owns|owned|bought|acquired|founded|runs|run|leads|led|heads|headed)\b"),
    re.compile(r"\bwhich\s+(owns|owned|bought|acquired|founded|runs|run|leads|led|heads|headed)\b"),
    re.compile(r"\bwhose\b"),
    re.compile(r"\bparent company\b"),
    re.compile(r"\bowner of\b"),
]


# ---------------------------------------------------------------------------
# Semantic prototype banks
# ---------------------------------------------------------------------------

_SEMANTIC_FACT_TYPE_EXAMPLES: Dict[str, List[str]] = {
    "market": [
        "what is apple stock price now",
        "will tesla shares rise next week",
        "aapl quote today",
        "who runs microsoft",
        "who founded amazon",
    ],
    "sports_live": [
        "what is the yankees score right now",
        "who won the last red sox game",
        "live score of arsenal match",
        "who won the latest ipl match",
        "nba game score tonight",
    ],
    "news_live": [
        "what happened at openai today",
        "latest news about tesla",
        "breaking news on ukraine",
        "headline update for google",
    ],
    "political": [
        "who is the prime minister of india",
        "who is the president of france",
        "who is the chief minister of delhi",
        "latest election result in germany",
    ],
    "historical": [
        "what is the capital of japan",
        "who invented the telephone",
        "who founded amazon in 1994",
        "when was alan turing born",
    ],
    "scientific": [
        "what is dark matter made of",
        "latest study on climate change",
        "how do vaccines work",
        "quantum computing breakthrough",
    ],
    "technology": [
        "what is react server components",
        "latest ai model release",
        "difference between python and javascript",
        "how do llms work",
    ],
    "coding": [
        "write a python function to reverse a string",
        "how do i fix this javascript error",
        "sql join example",
        "implement binary search in java",
    ],
    "personal": [
        "best diet plan for weight loss",
        "how can i improve my sleep",
        "should i change careers",
        "meal plan for muscle gain",
    ],
    "opinion": [
        "what is the best programming language",
        "is react better than vue",
        "what do people think about electric vehicles",
        "which laptop is worth buying",
    ],
}

_SEMANTIC_RELATION_EXAMPLES: Dict[str, List[str]] = {
    "org_leader": [
        "who runs microsoft",
        "who leads apple",
        "who is in charge of google",
        "who is at the helm of amazon",
    ],
    "org_finance_leader": [
        "who is the cfo of microsoft",
        "who leads finance at apple",
    ],
    "org_founder": [
        "who founded amazon",
        "who started tesla",
        "who created netflix",
    ],
    "capital": [
        "what is the capital of japan",
        "which city is the capital of germany",
        "capital city of australia",
    ],
    "winner": [
        "who won the last ipl match",
        "who won the latest yankees game",
        "winner of the most recent super bowl",
    ],
    "live_score": [
        "what is the live score of the lakers game",
        "current score in the red sox game",
        "scorecard for the india match",
    ],
    "price_quote": [
        "what is apple stock price now",
        "aapl quote today",
        "how much is tesla stock trading at",
    ],
    "inventor": [
        "who invented the telephone",
        "who was the inventor of the light bulb",
    ],
    "news_update": [
        "what happened at openai today",
        "latest news about tesla",
        "breaking news on microsoft",
    ],
    "head_of_state": [
        "who is the president of france",
        "who is the prime minister of india",
        "who leads the government of canada",
    ],
    "sci_formula": [
        "what is the chemical formula for water",
        "molecular formula for carbon dioxide",
        "chemical composition of salt",
        "what is the formula for glucose",
    ],
    "sci_boiling_point": [
        "what is the boiling point of water",
        "at what temperature does ethanol boil",
        "boiling point of nitrogen",
        "what temperature does water boil at",
    ],
    "sci_melting_point": [
        "what is the melting point of iron",
        "at what temperature does ice melt",
        "melting point of gold",
    ],
    "sci_atomic_property": [
        "what is the atomic number of carbon",
        "atomic mass of oxygen",
        "molar mass of water",
    ],
    "sci_physical_constant": [
        "what is the speed of light",
        "value of planck constant",
        "gravitational constant value",
    ],
    "demographic_population": [
        "what is the population of india",
        "how many people live in tokyo",
        "number of inhabitants in berlin",
    ],
}

_SEMANTIC_TARGET_VARIABLE_EXAMPLES: Dict[str, List[str]] = {
    "stock_price": [
        "what is apple stock price now",
        "will tesla shares rise next week",
        "quote for microsoft stock",
    ],
    "match_winner": [
        "who won the last yankees game",
        "winner of the latest ipl match",
        "who won the most recent super bowl",
    ],
    "live_score": [
        "current score of the lakers game",
        "live score in the india match",
    ],
    "ceo": [
        "who runs microsoft",
        "who is the ceo of tesla",
    ],
    "founder": [
        "who founded amazon",
        "who started google",
    ],
    "capital": [
        "capital of japan",
        "which city is the capital of australia",
    ],
    "news": [
        "latest news on openai",
        "breaking news about tesla",
    ],
    "weather": [
        "weather in san francisco tomorrow",
        "will it rain in boston this weekend",
    ],
    "definition": [
        "what is a transformer model",
        "define recursion",
    ],
    "economic_indicator": [
        "what is the gdp of liechtenstein",
        "what is the gdp per capita of singapore",
        "what is the inflation rate in the uk",
        "what is the unemployment rate in germany",
    ],
    "chemical_formula": [
        "what is the chemical formula for water",
        "molecular formula of glucose",
    ],
    "boiling_point": [
        "boiling point of water",
        "what temperature does ethanol boil at",
    ],
    "melting_point": [
        "melting point of iron",
        "what temperature does gold melt at",
    ],
    "atomic_property": [
        "atomic number of carbon",
        "molar mass of water",
    ],
    "physical_constant": [
        "speed of light in vacuum",
        "value of the gravitational constant",
    ],
    "population": [
        "population of india",
        "how many people live in new york city",
    ],
}

_FACT_TYPE_PROTOTYPES = _PrototypeClassifier(_SEMANTIC_FACT_TYPE_EXAMPLES)
_RELATION_PROTOTYPES = _PrototypeClassifier(_SEMANTIC_RELATION_EXAMPLES)
_TARGET_PROTOTYPES = _PrototypeClassifier(_SEMANTIC_TARGET_VARIABLE_EXAMPLES)


# ---------------------------------------------------------------------------
# Query Understanding Layer
# ---------------------------------------------------------------------------

class QueryUnderstandingLayer:
    """
    Stateless transformer: raw query string → QueryResult.
    All methods are synchronous; call `process()` directly.
    """

    def process(self, raw_query: str) -> QueryResult:
        logger.debug(f"Processing raw query: {raw_query!r}")

        normalised = normalise_query(raw_query)

        intent        = self._classify_intent(normalised)
        time_sensitive = self._classify_time_sensitivity(normalised)
        entities      = self._extract_entities(raw_query)   # preserve case for NER
        relation_type = self._classify_relation_type(normalised, entities)
        intent        = self._reconcile_intent(normalised, intent, relation_type)
        fact_type     = self._classify_fact_type(normalised, intent, relation_type)
        relation_type = self._reconcile_relation_type(normalised, fact_type, relation_type)
        fact_type, time_sensitive = self._refine_fact_profile(
            normalised,
            fact_type,
            relation_type,
            time_sensitive,
        )
        answer_type   = self._classify_answer_type(relation_type, normalised)
        query_class   = self._classify_query_class(
            intent, time_sensitive, fact_type, entities
        )

        # ── New axes ──────────────────────────────────────────────────
        time_scope, time_horizon  = self._classify_time_scope(normalised)
        target_variable           = self._classify_target_variable(normalised, relation_type, fact_type)
        answer_modality           = self._classify_answer_modality(normalised, time_scope)
        verifiability             = self._classify_verifiability(
            normalised, time_scope, relation_type, intent,
            time_sensitive, answer_modality,
        )
        entities, linked_entities = self._link_entities(
            raw_query,
            normalised,
            entities,
            relation_type,
            fact_type,
            target_variable,
        )
        canonical_q   = self._canonicalise(
            normalised,
            entities,
            relation_type=relation_type,
            target_variable=target_variable,
            linked_entities=linked_entities,
            time_scope=time_scope,
        )

        # ── QueryProfile v2 axes ──────────────────────────────────────────
        domain     = _FACT_TYPE_TO_DOMAIN.get(fact_type, "general")
        risk_level = self._classify_risk_level(normalised, domain, answer_modality)
        user_goal  = self._classify_user_goal(normalised, intent)

        result = QueryResult(
            raw_query       = raw_query,
            intent          = intent,
            time_sensitive  = time_sensitive,
            entities        = entities,
            canonical_query = canonical_q,
            query_class     = query_class,
            fact_type       = fact_type,
            relation_type   = relation_type,
            answer_type     = answer_type,
            verifiability   = verifiability,
            answer_modality = answer_modality,
            target_variable = target_variable,
            time_scope      = time_scope,
            time_horizon    = time_horizon,
            linked_entities = linked_entities,
            domain          = domain,
            risk_level      = risk_level,
            user_goal       = user_goal,
        )

        logger.debug(
            f"  intent={intent}  time={time_sensitive}  "
            f"class={query_class}  fact_type={fact_type}  "
            f"relation={relation_type}  answer_type={answer_type}  "
            f"verifiability={verifiability}  modality={answer_modality}  "
            f"target={target_variable}  scope={time_scope}/{time_horizon}  "
            f"domain={domain}  risk={risk_level}  goal={user_goal}  "
            f"entities={entities}  linked={linked_entities}"
        )
        return result

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    # Phrase-level opinion triggers that must be checked before any other intent.
    # Single-word signals like "better" or "best" can appear in factual queries
    # ("who is better at X", "what is the best capital") so phrase-level context
    # disambiguates subjective preference questions from factual lookups.
    _STRONG_OPINION_PHRASES = (
        "do you think",
        "in your opinion",
        "is it better",
        "is python better",
        "is javascript better",
        "better than",
        "which is better",
        "best programming language",
        "best language to learn",
        "should i learn",
        "pros and cons",
        "worth learning",
        "remote work better",
        "office work better",
        "is remote work",
        "is office work",
    )

    def _classify_intent(self, q: str) -> str:
        words = set(q.lower().split())
        q_lower = q.lower()

        # Creative check first (highest priority before opinion)
        # Exception: "write a function / implement / algorithm" → coding, not creative
        is_creative = any(self._has_signal(q, sig) for sig in _CREATIVE_SIGNALS)
        is_coding_override = any(self._has_signal(q, sig) for sig in _CODING_VERB_OVERRIDES)
        if is_creative and not is_coding_override:
            return "creative"

        # Strong phrase-level opinion check: these phrases are unambiguously
        # subjective and must not be overridden by reasoning/multi-hop signals.
        if any(phrase in q_lower for phrase in self._STRONG_OPINION_PHRASES):
            return "opinion"

        # Multi-hop check (phrase-level)
        if any(self._has_signal(q, sig) for sig in _MULTI_HOP_SIGNALS):
            return "multi_hop"
        if any(self._has_signal(q, sig) for sig in _REASONING_SIGNALS):
            return "multi_hop"

        # Opinion — single word signals (lower priority than phrase-level above)
        if words & _OPINION_SIGNALS:
            return "opinion"

        return "factual"

    def _has_signal(self, q: str, signal: str) -> bool:
        if " " in signal:
            return signal in q
        return re.search(rf"\b{re.escape(signal)}\b", q) is not None

    def _classify_risk_level(self, q: str, domain: str, answer_modality: str) -> str:
        """
        Determine how much verification effort this query warrants.
        high   → financial decisions, health advice, job/legal legitimacy
        medium → live market data, breaking news, political statements
        low    → coding, creative, general knowledge, science facts
        """
        # Finance domain override — "invest in AAPL" may land in 'personal'
        # due to "should i" signals, but intent is financial
        effective_domain = domain
        if any(sig in q for sig in _FINANCE_DOMAIN_SIGNALS):
            effective_domain = "finance"

        # HIGH: user is about to act on this answer with real consequences
        if any(sig in q for sig in _HIGH_RISK_SIGNALS):
            return "high"
        # "legit", "scam", "fake" queries are always high-risk (trust verification)
        if any(word in q for word in ("legit", "scam", "fake offer", "trustworthy")):
            return "high"
        if effective_domain == "finance" and answer_modality == "recommendation":
            return "high"
        if domain == "health" and answer_modality in ("recommendation", "value"):
            return "high"

        # MEDIUM: important but not decision-critical
        if any(sig in q for sig in _MEDIUM_RISK_SIGNALS):
            return "medium"
        if effective_domain in ("finance", "news", "politics"):
            return "medium"

        # LOW: low-stakes, stable, or subjective
        return "low"

    def _classify_user_goal(self, q: str, intent: str) -> str:
        """
        Determine what the user wants to do with the answer.
        decide  → action-oriented ("should I", "is this legit", "worth it")
        compare → evaluation ("X vs Y", "better than", "pros and cons")
        create  → generation ("write", "compose", "generate")
        debug   → fix-oriented ("error", "not working", "fix my")
        learn   → default — understanding ("what is", "how does", "who is")
        """
        if intent == "creative":
            return "create"
        if any(sig in q for sig in _DEBUG_SIGNALS):
            return "debug"
        if any(sig in q for sig in _DECIDE_SIGNALS):
            return "decide"
        # Legitimacy / scam / legit → always decide
        if any(word in q for word in ("legit", "scam", "fake", "real offer", "trustworthy")):
            return "decide"
        if any(sig in q for sig in _COMPARE_SIGNALS):
            return "compare"
        return "learn"

    def _classify_time_sensitivity(self, q: str) -> str:
        words = set(q.lower().split())
        for sig in _CURRENT_SIGNALS:
            if sig in q:
                return "current"
        if words & _STATIC_SIGNALS or any(sig in q for sig in _STATIC_SIGNALS):
            return "static"
        return "unknown"

    def _extract_entities(self, raw: str) -> List[str]:
        """
        Placeholder NER: combine regex patterns with a small gazetteer.
        Returns deduplicated list of entity strings.
        """
        found: List[str] = []

        # Regex-based captures
        for pattern, _ in _ENTITY_PATTERNS:
            matches = re.findall(pattern, raw)
            found.extend(matches)

        # Gazetteer lookup (known proper nouns in lowercase map)
        lower = raw.lower()
        for alias, canonical in _CANONICAL_MAP.items():
            # only add canonical if the alias appears as a whole word
            if re.search(rf"\b{re.escape(alias)}\b", lower):
                found.append(canonical)

        # Deduplicate preserving order
        seen: set = set()
        deduped: List[str] = []
        for e in found:
            key = e.lower()
            if self._is_noise_entity(e):
                continue
            if key not in seen:
                seen.add(key)
                deduped.append(e)

        return self._collapse_redundant_entities(deduped)

    def _is_noise_entity(self, entity: str) -> bool:
        key = entity.strip().lower()
        # Economic measure terms are predicates, not subject entities.
        # Check BEFORE the generic all-caps acronym preservation rule so
        # "GDP", "CPI", etc. are not kept just because they are short acronyms.
        if entity.strip() in _ECONOMIC_MEASURE_TERMS or key in _ECONOMIC_MEASURE_TERMS:
            return True
        # Suppress generic entities that hurt retrieval more than they help.
        if re.fullmatch(r"[A-Z]{2,5}", entity.strip()):
            return False  # Preserve short acronyms like AI, NBA, NFL, USA.
        if key in _ENTITY_STOPWORDS:
            return True
        if re.match(r"^(?:what is|what's|who is|who's|will|would|can|could|should)\b", key):
            return True
        if len(key) <= 2 and not key.isdigit():
            return True
        if key.isdigit() and len(key) == 4:
            return False
        return False

    def _canonicalise(
        self,
        normalised: str,
        entities: List[str],
        relation_type: str = "unknown",
        target_variable: str = "unknown",
        linked_entities: Dict[str, str] | None = None,
        time_scope: str = "present",
    ) -> str:
        """
        Replace known aliases with canonical forms in the query string,
        producing a stable key for caching. For direct fact relations we also
        collapse paraphrases into a human-readable template so the same meaning
        maps to the same cache key without hurting downstream retrieval.
        """
        result = normalised
        for alias, canonical in _CANONICAL_MAP.items():
            result = re.sub(
                rf"\b{re.escape(alias)}\b", canonical.lower(), result
            )
        linked = linked_entities or {}
        subject = (
            linked.get("subject")
            or linked.get("competition_subject")
            or linked.get("ticker")
            or self._canonical_subject_fallback(entities)
        )
        subject = (subject or "").strip().lower()
        relation_key = (relation_type or "unknown").lower()
        target_key = (target_variable or "unknown").lower()

        if subject:
            if relation_key == "org_leader":
                return f"who is the ceo of {subject}"
            if relation_key == "org_finance_leader":
                return f"who is the cfo of {subject}"
            if relation_key == "org_founder":
                return f"who founded {subject}"
            if relation_key == "head_of_state":
                return f"who is the head of state of {subject}"
            if relation_key == "chief_minister":
                return f"who is the chief minister of {subject}"
            if relation_key == "capital":
                return f"what is the capital of {subject}"
            if relation_key == "inventor":
                return f"who invented {subject}"
            if relation_key == "price_quote" or target_key == "stock_price":
                return f"what is the stock price of {subject}"
            if relation_key == "economic_indicator" or target_key == "economic_indicator":
                return self._canonicalise_economic_indicator(result, subject)
            if relation_key == "news_update" or target_key == "news":
                return f"latest news about {subject}"
            if relation_key == "winner" or target_key == "match_winner":
                return f"who won the last {subject} match"
            if relation_key == "live_score" or target_key == "live_score":
                return f"what is the live score of {subject}"
            if relation_key == "sci_formula":
                return f"what is the chemical formula of {subject}"
            if relation_key == "sci_boiling_point":
                return f"what is the boiling point of {subject}"
            if relation_key == "sci_melting_point":
                return f"what is the melting point of {subject}"
            if relation_key == "sci_atomic_property":
                if "atomic number" in result:
                    return f"what is the atomic number of {subject}"
                if "atomic mass" in result:
                    return f"what is the atomic mass of {subject}"
                if "atomic weight" in result:
                    return f"what is the atomic weight of {subject}"
                if "molar mass" in result:
                    return f"what is the molar mass of {subject}"
                if "molecular weight" in result:
                    return f"what is the molecular weight of {subject}"
                return f"what is the atomic property of {subject}"
            if relation_key == "sci_physical_constant":
                if "speed of light" in result:
                    return "what is the speed of light"
                if "planck" in result:
                    return "what is planck constant"
                if "gravitational constant" in result:
                    return "what is the gravitational constant"
                if "avogadro" in result:
                    return "what is avogadro number"
                return result.strip()
            if relation_key == "demographic_population":
                return f"what is the population of {subject}"

        if relation_key == "live_score":
            return "what is the live score"
        if relation_key == "winner":
            return "who won the last match"
        if relation_key == "news_update":
            return "latest news"
        if relation_key == "price_quote":
            return "what is the stock price"
        if relation_key == "economic_indicator":
            return self._canonicalise_economic_indicator(result, "")

        return result.strip()

    def _canonicalise_economic_indicator(self, q: str, subject: str) -> str:
        q_lower = (q or "").lower()
        subject = (subject or "").strip().lower()
        if "gdp per capita" in q_lower or "per capita" in q_lower:
            return f"what is the gdp per capita of {subject}".strip() if subject else "what is the gdp per capita"
        if "gdp" in q_lower or "gross domestic product" in q_lower:
            return f"what is the gdp of {subject}".strip() if subject else "what is the gdp"
        if "inflation" in q_lower or "consumer price index" in q_lower or re.search(r"\bcpi\b", q_lower):
            return f"what is the inflation rate of {subject}".strip() if subject else "what is the inflation rate"
        if "unemployment" in q_lower or "jobless" in q_lower:
            return f"what is the unemployment rate of {subject}".strip() if subject else "what is the unemployment rate"
        if "interest rate" in q_lower or "repo rate" in q_lower or "base rate" in q_lower:
            return f"what is the interest rate of {subject}".strip() if subject else "what is the interest rate"
        if "exchange rate" in q_lower or "forex" in q_lower:
            return f"what is the exchange rate of {subject}".strip() if subject else "what is the exchange rate"
        if "trade balance" in q_lower or "trade deficit" in q_lower or "trade surplus" in q_lower:
            return f"what is the trade balance of {subject}".strip() if subject else "what is the trade balance"
        if "national debt" in q_lower or "public debt" in q_lower:
            return f"what is the national debt of {subject}".strip() if subject else "what is the national debt"
        if subject:
            return f"what is the economic indicator of {subject}"
        return "what is the economic indicator"

    def _canonical_subject_fallback(self, entities: List[str]) -> str:
        for entity in entities:
            candidate = (entity or "").strip()
            if not candidate:
                continue
            if self._is_noise_entity(candidate):
                continue
            return candidate
        return ""

    def _collapse_redundant_entities(self, entities: List[str]) -> List[str]:
        """
        Remove single-token fragments when a longer multi-word entity already
        covers them, e.g. ["Neil Armstrong", "Neil", "Armstrong"] → ["Neil Armstrong"].
        """
        tokenised = [
            (entity, tuple(re.findall(r"[a-z0-9]+", entity.lower())))
            for entity in entities
        ]
        kept: List[str] = []
        for entity, tokens in tokenised:
            if not tokens:
                continue
            is_fragment = False
            for other_entity, other_tokens in tokenised:
                if entity == other_entity:
                    continue
                if len(tokens) >= len(other_tokens):
                    continue
                if all(token in other_tokens for token in tokens):
                    is_fragment = True
                    break
            if not is_fragment:
                kept.append(entity)
        return kept

    def _link_entities(
        self,
        raw_query: str,
        normalised: str,
        entities: List[str],
        relation_type: str,
        fact_type: str,
        target_variable: str,
    ) -> Tuple[List[str], Dict[str, str]]:
        linked: Dict[str, str] = {}
        resolved = list(entities)

        subject = self._infer_subject_entity(normalised, relation_type, target_variable, entities)
        if subject:
            linked["subject"] = subject
            resolved = [
                existing for existing in resolved
                if not self._entity_redundant_with_subject(existing, subject)
            ]
            if not any(existing.lower() == subject.lower() for existing in resolved):
                resolved.append(subject)

        ticker_match = re.search(r"\b([A-Z]{1,5})\b", raw_query)
        stock_context = bool(
            re.search(r"\b(stock|stocks|share|shares|quote|ticker|trading at|market cap)\b", raw_query.lower())
            or (relation_type or "").lower() == "price_quote"
        )
        if ticker_match and target_variable == "stock_price" and stock_context:
            linked["ticker"] = ticker_match.group(1).upper()

        if fact_type == "sports_live" and subject:
            linked["competition_subject"] = subject

        return self._collapse_redundant_entities(resolved), linked

    def _entity_redundant_with_subject(self, entity: str, subject: str) -> bool:
        entity_key = re.sub(r"\b(?:game|match|score|scorecard|stock|stocks|share|shares|price|quote)\b", "", entity.lower())
        entity_key = re.sub(r"\s+", " ", entity_key).strip()
        subject_key = subject.lower().strip()
        return entity_key == subject_key or entity_key.startswith(subject_key) or subject_key.startswith(entity_key)

    def _infer_subject_entity(
        self,
        q: str,
        relation_type: str,
        target_variable: str,
        entities: List[str] | None = None,
    ) -> str:
        relation_key = (relation_type or "").lower()
        target_key = (target_variable or "").lower()

        patterns: List[str] = []
        if relation_key == "capital":
            patterns = [r"\bcapital of ([a-z0-9 .&'-]+)"]
        elif relation_key in {"org_leader", "org_finance_leader", "head_of_state", "chief_minister"}:
            patterns = [
                r"\bwho (?:runs|leads|heads) ([a-z0-9 .&'-]+)",
                r"\b(?:ceo|cfo|president|prime minister|head of|boss of|in charge of|at the helm of) ([a-z0-9 .&'-]+)",
                r"\bwho is (?:the )?(?:ceo|cfo|president|prime minister) of ([a-z0-9 .&'-]+)",
            ]
        elif relation_key == "org_founder":
            patterns = [
                r"\bwho (?:founded|started|created|launched) ([a-z0-9 .&'-]+)",
                r"\b(?:founder of|founded) ([a-z0-9 .&'-]+)",
            ]
        elif relation_key == "price_quote" or target_key == "stock_price":
            patterns = [
                r"\b([a-z0-9 .&-]+?)(?:'s|’s)\s+(?:stock|share)s?\s+price\b",
                r"\b(?:stock price|share price)\s+(?:of|for)\s+([a-z0-9 .&'-]+?)(?:\s+(?:now|today|currently|right now))?$",
                r"\bprice of ([a-z0-9 .&'-]+?)\s+(?:stock|shares?)\b",
                r"\b([a-z0-9 .&'-]+?) (?:stock|share)s? price\b",
                r"\bwill ([a-z0-9 .&'-]+?) (?:stock|shares?)\b",
                r"\b([a-z0-9 .&'-]+?) (?:stock|shares?)\b",
            ]
        elif relation_key == "economic_indicator" or target_key == "economic_indicator":
            patterns = [
                r"\b(?:gdp(?: per capita)?|gross domestic product|inflation rate?|inflation|unemployment rate?|unemployment|jobless rate?|interest rate|exchange rate|trade balance|national debt|public debt)\s+(?:of|for|in)\s+([a-z0-9 .&'-]+?)(?:\?|$)",
                r"\bwhat is (?:the )?(?:current )?(?:gdp(?: per capita)?|gross domestic product|inflation rate?|inflation|unemployment rate?|unemployment|jobless rate?|interest rate|exchange rate|trade balance|national debt|public debt)\s+(?:of|for|in)\s+([a-z0-9 .&'-]+?)(?:\?|$)",
            ]
        elif relation_key in {
            "sci_boiling_point", "sci_melting_point", "sci_formula",
            "sci_atomic_property", "sci_physical_constant",
        }:
            # Extract the substance/element: "boiling point of water" → "water"
            patterns = [
                r"\b(?:boiling point|melting point|freezing point|chemical formula|molecular formula|formula|"
                r"atomic number|atomic mass|atomic weight|molecular weight|molar mass|speed of light|"
                r"boils at|melts at|composition)\s+(?:of|for)\s+([a-z0-9 .&'-]+)",
                r"\b([a-z0-9 .&'-]+?)\s+(?:boiling point|melting point|formula|boils at|melts at)\b",
            ]

        elif relation_key in {"winner", "live_score"} or target_key in {"match_winner", "live_score"}:
            patterns = [
                # "who won the last Red Sox game" / "who won the latest Yankees game"
                r"\bwho won (?:the )?(?:last|latest|most recent)? ?([a-z0-9 .&'-]+?) (?:game|match|series)\b",
                r"\bwho won (?:the )?(?:last|latest|most recent)? ?([a-z0-9 .&'-]+)",
                # "what was the result of the Lakers game"
                r"\bresult of (?:the )?([a-z0-9 .&'-]+?) (?:game|match)\b",
                # "live score of the Lakers game" / "score of the Celtics game"
                r"\b(?:live score|current score|scorecard) (?:of |for )?(?:the )?([a-z0-9 .&'-]+?)(?:\s+game|\s+match)?\b",
                r"\bscore of (?:the )?([a-z0-9 .&'-]+)",
                # "Celtics game score" / "Yankees score tonight"
                r"\b([a-z0-9 .&'-]+?) (?:game|match) (?:score|result)\b",
            ]

            # Team-name direct match: if a known team appears anywhere in the query, use it
            for team in _KNOWN_SPORTS_TEAMS:
                if team in q:
                    return self._normalise_entity_text(team)
        elif relation_key == "news_update" or target_key == "news":
            patterns = [
                r"\b(?:latest|breaking|current|recent)?\s*news\s+(?:about|on|for)\s+([a-z0-9 .&'-]+)\b",
                r"\bwhat happened in ([a-z0-9 .&'-]+?)(?: today| now| recently)?\b",
                r"\bheadline(?:s)?\s+(?:about|on|for)\s+([a-z0-9 .&'-]+)\b",
                r"\bnews update\s+(?:about|on|for)\s+([a-z0-9 .&'-]+)\b",
            ]

        for pattern in patterns:
            match = re.search(pattern, q)
            if match:
                candidate = self._normalise_entity_text(match.group(1))
                if candidate and not self._looks_like_temporal_tail(candidate):
                    return candidate

        relation_entities = self._relation_candidate_entities(entities or [], relation_key, target_key)
        if relation_entities:
            return relation_entities[0]
        return ""

    def _normalise_entity_text(self, text: str) -> str:
        cleaned = re.sub(
            r"\b(?:now|today|currently|right now|this week|next week|tomorrow|yesterday|last|latest|most recent)\b",
            "",
            text or "",
        )
        cleaned = re.sub(
            r"^(?:what is|what's|who is|who's|will|would|can|could|should|the)\s+",
            "",
            cleaned.strip(),
        )
        # Second-pass article strip for cases like "what is the Apple" → after first pass: "the Apple" → "Apple"
        cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned.strip())
        cleaned = re.sub(
            r"^(?:of|for|at|from)\s+",
            "",
            cleaned.strip(),
        )
        cleaned = re.sub(r"(?:'s|’s)\b", "", cleaned.strip())
        cleaned = re.sub(
            r"\b(?:game|match|score|scorecard|stock|stocks|share|shares|price|quote)\b$",
            "",
            cleaned.strip(),
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?-")
        if not cleaned:
            return ""
        canonical = _CANONICAL_MAP.get(cleaned.lower())
        if canonical:
            return canonical
        if re.fullmatch(r"[A-Z]{1,5}", cleaned):
            return cleaned
        if cleaned.lower() in {"ai", "us", "uk", "eu", "usa", "nba", "nfl", "mlb", "nhl", "ipl", "fifa"}:
            return cleaned.upper()  # Preserve common acronym topics after normalisation.
        small_words = {"of", "the", "and", "for", "in", "on", "at"}
        return " ".join(
            word if word in small_words else word.capitalize()
            for word in cleaned.lower().split()
        )

    def _looks_like_temporal_tail(self, candidate: str) -> bool:
        tokens = [tok for tok in re.findall(r"[a-z0-9]+", (candidate or "").lower()) if tok]
        if not tokens:
            return True
        temporal = {
            "now", "today", "currently", "right", "latest", "recent", "current",
            "tomorrow", "yesterday", "week", "month", "year",
        }
        return all(token in temporal for token in tokens)

    def _relation_candidate_entities(
        self,
        entities: List[str],
        relation_type: str,
        target_variable: str,
    ) -> List[str]:
        """
        Prefer structurally extracted entities over tail captures like "Right"
        when the relation already tells us the query is about a company/team/topic.
        """
        relation_key = (relation_type or "").lower()
        target_key = (target_variable or "").lower()
        candidates: List[str] = []
        for entity in entities:
            cleaned = self._normalise_entity_text(entity)
            if not cleaned or self._is_noise_entity(cleaned) or self._looks_like_temporal_tail(cleaned):
                continue
            candidates.append(cleaned)
        if not candidates:
            return []

        if relation_key in {"price_quote", "org_leader", "org_finance_leader", "org_founder"} or target_key == "stock_price":
            scored = sorted(
                candidates,
                key=lambda item: (
                    int(bool(re.search(r"[A-Z]", item))),
                    int(" " in item),
                    len(item),
                ),
                reverse=True,
            )
            return scored
        return candidates

    def _classify_fact_type(self, q: str, intent: str, relation_type: str) -> str:
        scores: Dict[str, int] = {ft: 0 for ft in _FACT_TYPE_SIGNALS}
        words = set(q.lower().split())

        for fact_type, signals in _FACT_TYPE_SIGNALS.items():
            # Word-level match
            scores[fact_type] += len(words & signals)
            # Phrase-level match
            for sig in signals:
                if " " in sig and sig in q:
                    scores[fact_type] += 2  # bonus for phrase match

        heuristic_best = max(scores, key=lambda ft: scores[ft])
        semantic_best, semantic_score, semantic_margin = self._semantic_label(
            q,
            _FACT_TYPE_PROTOTYPES,
        )

        # Semantic classification should carry broad domain understanding for
        # unseen wording (baseball, unfamiliar tickers, paraphrases). When the
        # rule table is silent or weak, let the semantic prototypes lead.
        heuristic_score = scores[heuristic_best]
        heuristic_strong = (
            heuristic_score >= 2
            or (heuristic_best in {"coding", "personal", "opinion"} and heuristic_score >= 1)
        )

        if heuristic_strong:
            chosen = heuristic_best
        elif (
            semantic_best != "unknown"
            and semantic_score >= 0.39
            and (
                heuristic_score == 0
                or semantic_best == heuristic_best
                or semantic_margin >= 0.05
            )
        ):
            chosen = semantic_best
        else:
            chosen = heuristic_best

        if heuristic_score == 0 and chosen == heuristic_best:
            # Direct relation signals are more precise than domain keywords.
            relation_fact_type = self._fact_type_from_relation(relation_type)
            if relation_fact_type != "unknown":
                return relation_fact_type
            # Company-role queries are dynamic even when they miss the keyword tables.
            if any(sig in q for sig in ("ceo", "founder", "executive", "company")):
                return "market"
            # No content signals matched — fall back to intent-based type
            return "opinion" if intent == "opinion" else "unknown"

        # Known team name + any dynamic signal → sports_live regardless of heuristic
        q_has_team = any(team in q for team in _KNOWN_SPORTS_TEAMS)
        if q_has_team and (words & _SPORTS_DYNAMIC_SIGNALS):
            return "sports_live"

        if chosen == "sports" and (words & _SPORTS_DYNAMIC_SIGNALS):
            # Sports result/score questions need the dynamic agent/tool path.
            return "sports_live"
        return chosen

    def _classify_relation_type(self, q: str, entities: List[str]) -> str:
        pattern_match = "unknown"
        for pattern, relation_type in _RELATION_PATTERNS:
            if pattern.search(q):
                pattern_match = relation_type
                break

        # Explicit relation patterns are the highest-precision signal we have.
        # Do not let a broad semantic prototype override "founded"/"ceo"/"capital"
        # style matches, or semantic drift will collapse distinct relations.
        if pattern_match != "unknown":
            return pattern_match

        # General market overview queries ("how is stock market today", "how is the market doing")
        # must not be classified as price_quote — they have no specific ticker/company.
        _GENERAL_MARKET_PHRASES = (
            "stock market", "the market", "market today", "market doing",
            "market performance", "market overview", "market right now",
        )
        if any(sig in q for sig in _GENERAL_MARKET_PHRASES):
            return "unknown"

        semantic_best, semantic_score, semantic_margin = self._semantic_label(
            q,
            _RELATION_PROTOTYPES,
        )
        if (
            semantic_best != "unknown"
            and semantic_score >= 0.43
            and (
                pattern_match == "unknown"
                or semantic_best == pattern_match
                or semantic_margin >= 0.06
            )
        ):
            return semantic_best
        # "CM" is ambiguous, so only expand it when the query also looks political/state-specific.
        if re.search(r"\bcm\b", q):
            political_context = any(
                hint in q for hint in (
                    "chief minister", "assembly", "state", "government", "minister", "politics",
                )
            )
            entity_context = any(entity.lower() in _STATE_HINTS for entity in entities)
            if political_context or entity_context:
                return "chief_minister"

        return "unknown"

    def _reconcile_relation_type(self, q: str, fact_type: str, relation_type: str) -> str:
        fact_key = (fact_type or "").lower()
        relation_key = (relation_type or "").lower()
        if relation_key == "unknown":
            return relation_type

        # Domain-specific paths like coding/personal/science should not inherit
        # a sports/market relation just because the semantic prototypes were
        # overconfident on a short paraphrase.
        if fact_key in {"coding", "personal", "scientific", "technology"} and relation_key in {
            "live_score", "winner", "price_quote", "news_update",
        }:
            return "unknown"

        # Explicit coding-style prompts should not carry factual relations.
        if fact_key == "coding" and re.search(
            r"\b(function|class|method|algorithm|bug|debug|traceback|python|javascript|java|typescript|sql)\b",
            q,
        ):
            return "unknown"
        return relation_type

    def _reconcile_intent(self, q: str, intent: str, relation_type: str) -> str:
        if intent != "multi_hop":
            return intent
        if relation_type not in _DIRECT_FACT_RELATIONS:
            return intent
        if self._looks_compositional(q):
            # Keep real multi-hop/compositional queries on the reasoning path.
            return intent
        # Direct relation questions like "Who founded Amazon?" should not stay multi-hop
        # just because an early heuristic saw a phrase-level reasoning signal.
        return "factual"

    def _looks_compositional(self, q: str) -> bool:
        return any(pattern.search(q) for pattern in _COMPOSITIONAL_PATTERNS)

    def _classify_answer_type(self, relation_type: str, q: str) -> str:
        if relation_type in _RELATION_TO_ANSWER_TYPE:
            return _RELATION_TO_ANSWER_TYPE[relation_type]
        if q.startswith("who "):
            return "person"
        if q.startswith("when "):
            return "date"
        if q.startswith("where "):
            return "place"
        if q.startswith("what is ") or q.startswith("what are "):
            return "description"
        return "unknown"

    def _refine_fact_profile(
        self,
        q: str,
        fact_type: str,
        relation_type: str,
        time_sensitive: str,
    ) -> Tuple[str, str]:
        refined_fact_type = fact_type
        refined_time = time_sensitive

        if relation_type == "price_quote":
            refined_fact_type = "market"
            refined_time = "current"
        elif relation_type in {"org_leader", "org_finance_leader"}:
            refined_fact_type = "market"
            if refined_time == "unknown":
                refined_time = "current"
        elif relation_type in {"chief_minister", "head_of_state"}:
            refined_fact_type = "political"
            if refined_time == "unknown":
                refined_time = "current"
        elif relation_type == "org_founder":
            refined_fact_type = "historical"
            if refined_time == "unknown":
                refined_time = "static"
        elif relation_type == "capital":
            refined_fact_type = "historical"
            refined_time = "static"
        elif relation_type == "inventor":
            if refined_fact_type == "unknown":
                refined_fact_type = "historical"
            if refined_time == "unknown":
                refined_time = "static"
        elif relation_type == "economic_indicator":
            # Economic indicators (GDP, inflation, unemployment…) are market-adjacent:
            # the figures change periodically so treat them as current-state market data.
            # Historical year in the query (e.g. "GDP in 2010") is handled by time_sensitive
            # already being "static" from _classify_time_sensitivity.
            refined_fact_type = "market"
            if refined_time == "unknown":
                refined_time = "current"
        elif relation_type == "news_update":
            refined_fact_type = "news_live"
            refined_time = "current"
        elif relation_type in {"winner", "live_score"}:
            # Historical year guard: if the query explicitly references a past year
            # that predates the live sports API coverage window (~2008+), route to
            # "historical" instead of "sports_live".  API-Sports has no data before
            # roughly 2008–2010, so sending a "Champions League 1987" query there
            # returns nothing and the system falls through to UNABLE_TO_VERIFY.
            _year_match = re.search(r"\b((?:19|20)\d{2})\b", q)
            _current_year = int(_time.strftime("%Y"))
            if _year_match and int(_year_match.group(1)) < (_current_year - 2):
                # Definitely a past event — route to Wikipedia/historical path
                refined_fact_type = "historical"
                if refined_time == "unknown":
                    refined_time = "static"
            else:
                refined_fact_type = "sports_live"
                if refined_time == "unknown":
                    refined_time = "current"

        return refined_fact_type, refined_time

    # -----------------------------------------------------------------------
    # New axes: time_scope / target_variable / answer_modality / verifiability
    # -----------------------------------------------------------------------

    def _classify_time_scope(self, q: str) -> tuple:
        """
        Returns (time_scope, time_horizon).
        time_scope : past | present | future
        time_horizon: 1d | 1w | 1m | 1y | unknown  (only meaningful when future)
        """
        # Check future phrases (ordered longest-first, so "next few weeks" wins over "next week")
        for phrase in _FUTURE_PHRASES:
            if phrase in q:
                horizon = self._extract_time_horizon(q)
                return "future", horizon

        # Strong standalone future signals
        words = set(q.lower().split())
        if words & _FUTURE_SIGNALS_STRONG:
            horizon = self._extract_time_horizon(q)
            return "future", horizon

        # "will <X>" pattern — broad but effective for future questions
        # Skip common names ("Will Smith", "Will Ferrell") by requiring a non-name word
        if re.search(r"\bwill\s+(?!smith\b|ferrell\b|strong\b|power\b)(\w+)\b", q):
            return "future", self._extract_time_horizon(q)

        # Modal verb (might/could) + present-window phrase = forward-looking
        # e.g. "Why might Apple move this week?"
        if re.search(r"\b(might|could)\b", q) and re.search(
            r"\b(this week|this month|this year|this quarter|soon|ahead|going forward)\b", q
        ):
            return "future", self._extract_time_horizon(q)

        # Modal verb + movement/outcome verb = forward-looking even without time phrase
        # e.g. "might rise", "could win", "could drop", "might happen"
        if re.search(
            r"\b(might|could)\s+(?:\w+\s+)?(?:rise|fall|drop|gain|lose|move|change|win|crash|recover|happen|grow|decline)\b",
            q,
        ):
            return "future", self._extract_time_horizon(q)

        # Past signals — years clearly in the past (before 2023) are strong past indicators
        year_match = re.search(r"\b(1[0-9]{3}|20(?:0[0-9]|1[0-9]|2[0-2]))\b", q)
        if year_match:
            return "past", "unknown"

        past_phrases = {
            "last year", "last month", "last week", "last night",
            "yesterday", "ago", "history of", "historical",
            "used to", "back in", "in the past", "last season",
        }
        # "won" kept intentionally — "who won the last match" is past.
        # "founded"/"invented" omitted — they appear in timeless fact queries
        # like "who founded Amazon?" which routing treats as ground_truth.
        past_words = {"was", "were", "had", "did", "died", "won", "born"}
        if any(p in q for p in past_phrases):
            return "past", "unknown"
        if words & past_words and "current" not in q and "who founded" not in q:
            return "past", "unknown"

        return "present", "unknown"

    def _extract_time_horizon(self, q: str) -> str:
        """Best-effort horizon extraction from a future-scope query."""
        if re.search(r"\b(tomorrow|1\s*day|next\s*24\s*hours?|24\s*h)\b", q):
            return "1d"
        if re.search(r"\b(this\s*week|next\s*week|in\s*[2-7]\s*days?|few\s*days?)\b", q):
            return "1w"
        if re.search(r"\b(this\s*month|next\s*month|in\s*[2-4]\s*weeks?|few\s*weeks?|30\s*days?)\b", q):
            return "1m"
        if re.search(r"\b(this\s*year|next\s*year|in\s*[2-6]\s*months?|quarter)\b", q):
            return "1y"
        return "unknown"

    def _classify_target_variable(
        self, q: str, relation_type: str, fact_type: str
    ) -> str:
        """
        What entity/value is the user asking about?
        relation_type gets first priority; keyword scan second; fact_type fallback last.
        """
        if relation_type in _RELATION_TO_TARGET_VARIABLE:
            return _RELATION_TO_TARGET_VARIABLE[relation_type]
        if re.search(
            r"\b(gdp(?: per capita)?|gross domestic product|inflation|consumer price index|cpi|"
            r"unemployment|jobless rate|interest rate|exchange rate|trade balance|national debt|public debt)\b",
            q,
        ):
            return "economic_indicator"
        # General market overview queries ("stock market today", "market doing") have no
        # specific ticker — resolve before semantics so the embedding can't override this.
        _GENERAL_MARKET_TV = (
            "stock market", "the market", "market today", "market doing",
            "market performance", "market overview",
        )
        if fact_type == "market" and any(sig in q for sig in _GENERAL_MARKET_TV):
            return "market_data"
        semantic_best, semantic_score, semantic_margin = self._semantic_label(
            q,
            _TARGET_PROTOTYPES,
        )
        if semantic_best != "unknown" and semantic_score >= 0.39 and semantic_margin >= 0.03:
            return semantic_best
        # Add stock/crypto signals not covered by relation_type (e.g. "stock go up",
        # "AAPL rise", "crypto crash") before the generic keyword map.
        if re.search(
            r"\b(stock|stocks|shares|share price|equity|"
            r"aapl|tsla|amzn|goog|msft|nvda|meta|nflx|"
            r"btc|eth|bitcoin|ethereum|crypto|cryptocurrency|"
            # Major company names — safe because relation_type check runs first,
            # so "CEO of Apple" already returned "ceo" before reaching this point.
            r"apple|tesla|amazon|google|microsoft|nvidia|netflix|"
            r"samsung|alibaba|tencent|shopify|coinbase)\b",
            q,
        ):
            return "stock_price"
        for signal_set, label in _TARGET_VARIABLE_KEYWORD_MAP:
            if any((s in q) for s in signal_set):
                return label
        # Fact-type fallback: market queries that didn't match any pattern above
        # are almost certainly about prices / company financials.
        if fact_type == "market":
            return "stock_price"
        return "unknown"

    def _semantic_label(
        self,
        text: str,
        classifier: _PrototypeClassifier,
    ) -> Tuple[str, float, float]:
        return classifier.classify(text)

    def _fact_type_from_relation(self, relation_type: str) -> str:
        return {
            "price_quote": "market",
            "org_leader": "market",
            "org_finance_leader": "market",
            "economic_indicator": "market",
            "org_founder": "historical",
            "capital": "historical",
            "inventor": "historical",
            "live_score": "sports_live",
            "winner": "sports_live",
            "news_update": "news_live",
            "head_of_state": "political",
            "chief_minister": "political",
        }.get((relation_type or "").lower(), "unknown")

    def _classify_answer_modality(self, q: str, time_scope: str) -> str:
        """
        What form should the answer take?

        Priority order:
          1. Explicit probability phrases ("likely", "chances of", …)
          2. Explicit explanation phrases ("why", "explain", "what caused", …)
             — these win over the future-modal rule so "Why could X happen?" stays
             an explanation, not a probability.
          3. Future + modal verb (any remaining future question with will/could/might)
          4. Recommendation phrases ("should I", "best option", …)
          5. Default: value (single fact)
        """
        if any(p in q for p in _PROBABILITY_PHRASES):
            return "probability"
        # "Why / explain / what caused" questions are always causal explanations,
        # even when they contain modal verbs or refer to future events.
        if any(p in q for p in _EXPLANATION_PHRASES):
            return "explanation"
        # Remaining future questions with modal verbs are asking about uncertain
        # outcomes — treat as probability.
        if time_scope == "future" and re.search(r"\b(will|might|could|going to|may)\b", q):
            return "probability"
        if any(p in q for p in _RECOMMENDATION_PHRASES):
            return "recommendation"
        return "value"

    def _classify_verifiability(
        self,
        q: str,
        time_scope: str,
        relation_type: str,
        intent: str,
        time_sensitive: str,
        answer_modality: str,
    ) -> str:
        """
        Primary routing key — maps directly to the pipeline decision state
        without any intermediate operator→state translation.

        Rules (in priority order):
          1. future time scope → speculative  (no ground truth can exist yet)
          2. probability modality             → speculative
          3. analytical signals               → analytical
          4. multi_hop intent without a
             direct-fact relation             → analytical
          5. stable relations                 → ground_truth
          6. static time-sensitivity          → historical
          7. dynamic relations / current      → current_state
          8. fallback                         → ground_truth
        """
        # 1. Future has no ground truth
        if time_scope == "future":
            return "speculative"

        # 2. Probability framing even in present tense is speculative
        if answer_modality == "probability":
            return "speculative"

        # 3. Explicit analytical phrases
        if any(p in q for p in _ANALYTICAL_PHRASES):
            return "analytical"

        # 4. Multi-hop intent without a direct-fact shortcut → analytical
        if intent == "multi_hop" and relation_type not in _DIRECT_FACT_RELATIONS:
            return "analytical"

        # 5. Past-scoped queries are historical — the event has already occurred
        # and can be looked up, regardless of relation type.
        if time_scope == "past":
            return "historical"

        # 6. Relations whose answers are permanently stable
        if relation_type in {"capital", "inventor", "org_founder"}:
            return "ground_truth"

        # 7. Static time-sensitivity = stable fact that can be looked up
        if time_sensitive == "static":
            return "historical"

        # 8. Dynamic relations that need live / recent data
        if time_sensitive == "current" or relation_type in {
            "org_leader", "org_finance_leader", "chief_minister", "head_of_state",
            "price_quote", "live_score", "winner", "news_update",
            "economic_indicator",
        }:
            return "current_state"

        return "ground_truth"

    def _classify_query_class(
        self,
        intent: str,
        time_sensitive: str,
        fact_type: str,
        entities: List[str],
    ) -> str:
        # Creative intent always wins — "write a haiku about Python" is creative,
        # not a coding question, even though "Python" scores as a coding signal.
        if intent == "creative":
            return "creative"
        if fact_type == "coding":
            return "code"
        if fact_type == "personal":
            return "personal"
        if intent == "opinion" or fact_type == "opinion":
            return "opinion"
        if intent == "multi_hop":
            return "reasoning"
        if time_sensitive == "current" or fact_type in {"market", "news_live", "sports_live", "political"}:
            return "factual_dynamic"
        # Everything else is stable enough to treat as factual-static routing.
        return "factual_static"
