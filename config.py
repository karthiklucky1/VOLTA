"""
VOLTA System Configuration
All tunable parameters for the Verification-Orchestrated LLM Architecture.
"""

from dotenv import load_dotenv
from dataclasses import dataclass, field
from typing import Dict

# Load local env eagerly so direct startup commands (`python -c ...`) see Redis/API config too.
load_dotenv()


@dataclass
class CacheConfig:
    # Exact cache
    exact_max_size: int = 1000

    # Semantic cache
    semantic_similarity_threshold: float = 0.82
    semantic_max_size: int = 500
    embedding_dim: int = 64

    # Cross-encoder reranking
    cross_encoder_threshold: float = 0.60

    # TTL defaults (seconds)
    ttl_verified: int = 86_400        # 24 h
    ttl_updated: int = 43_200         # 12 h
    ttl_conflicting: int = 3_600      # 1 h
    ttl_provisional: int = 1_800      # 30 min

    # Fact-type TTL overrides (seconds)
    fact_type_ttl: Dict[str, int] = field(default_factory=lambda: {
        "political":      21_600,    # 6 h  – high churn
        "sports":         10_800,    # 3 h
        "sports_live":       30,     # 30 sec – ball by ball
        "market":          1_800,    # 30 min – very high churn
        "news_live":         300,    # 5 min – breaking news
        "scientific":    604_800,    # 7 days – slow churn
        "historical":  2_592_000,    # 30 days – rarely changes
        "technology":     86_400,    # 1 day
        "opinion":         3_600,    # 1 h
        "coding":       2_592_000,   # 30 days – community verified answers
        "personal":        3_600,    # 1 h
    })
    relation_ttl_windows: Dict[str, tuple[int, int, int]] = field(default_factory=lambda: {
        # fresh, soft-stale, hard-stale
        "price_quote":        (30, 120, 300),
        "live_score":         (30, 120, 300),
        "winner":             (300, 3_600, 10_800),
        "news_update":        (300, 1_800, 7_200),
        "org_leader":         (21_600, 86_400, 259_200),
        "org_finance_leader": (21_600, 86_400, 259_200),
        "head_of_state":      (3_600, 21_600, 86_400),
        "chief_minister":     (3_600, 21_600, 86_400),
        "capital":            (2_592_000, 15_552_000, 31_536_000),
        "org_founder":        (2_592_000, 15_552_000, 31_536_000),
        "inventor":           (2_592_000, 15_552_000, 31_536_000),
        "sci_formula":        (2_592_000, 7_776_000, 31_536_000),
        "sci_boiling_point":  (2_592_000, 7_776_000, 31_536_000),
        "sci_melting_point":  (2_592_000, 7_776_000, 31_536_000),
        "sci_atomic_property":(2_592_000, 7_776_000, 31_536_000),
        "sci_physical_constant": (2_592_000, 7_776_000, 31_536_000),
    })
    fact_type_ttl_windows: Dict[str, tuple[int, int, int]] = field(default_factory=lambda: {
        "market":      (30, 120, 300),
        "sports_live": (30, 120, 300),
        "news_live":   (300, 1_800, 7_200),
        "political":   (3_600, 21_600, 86_400),
        "sports":      (300, 3_600, 10_800),
        "technology":  (86_400, 604_800, 2_592_000),
        "scientific":  (2_592_000, 7_776_000, 31_536_000),
        "historical":  (2_592_000, 15_552_000, 31_536_000),
        "coding":      (2_592_000, 15_552_000, 31_536_000),
        "personal":    (3_600, 21_600, 86_400),
        "opinion":     (1_800, 7_200, 21_600),
    })


@dataclass
class ModelConfig:
    # Draft model simulation
    vocab_size: int = 50_257
    max_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9

    # Confidence thresholds
    high_confidence_threshold: float = 0.80
    low_confidence_threshold: float = 0.50
    high_entropy_threshold: float = 3.5
    grounding_context_limit: int = 2
    consensus_candidate_count: int = 3
    consensus_force_verify_threshold: float = 0.40


@dataclass
class VerificationConfig:
    # Pre-gate thresholds
    speculative_verify_confidence_floor: float = 0.65
    verify_first_trust_floor: float = 0.40

    # Critical fact types that always use verify-first
    verify_first_fact_types: tuple = ("political", "market")

    # Fact types that skip verification for speed
    skip_verify_fact_types: tuple = ("historical", "opinion")  # opinion handled differently

    # Post-gate
    post_gate_correction_threshold: float = 0.55  # below → request verification even if pre said skip
    verify_confidence_threshold: float = 0.75
    hold_draft_confidence_threshold: float = 0.60
    conflict_score_margin: float = 0.15

    # Orchestrator
    max_agent_hops: int = 3
    agent_timeout_seconds: float = 4.0      # hard ceiling for ALL agents combined
    per_agent_timeout_seconds: float = 3.0  # max time any single agent may take
    agent_circuit_breaker_threshold: int = 3   # open the circuit after N consecutive agent failures
    agent_circuit_breaker_cooldown_seconds: int = 60  # keep the circuit open briefly to shed load


@dataclass
class ReliabilityConfig:
    # Per-user request budgeting
    rate_limit_window_seconds: int = 60
    default_requests_per_window: int = 12
    extended_requests_per_window: int = 30
    verified_requests_per_window: int = 60
    extended_access_min_coins: int = 500
    verified_access_min_coins: int = 1000

    # Outbound HTTP retries
    http_retry_attempts: int = 2
    http_initial_backoff_seconds: float = 0.20
    http_max_backoff_seconds: float = 0.80
    http_retry_statuses: tuple = (408, 429, 500, 502, 503, 504)


@dataclass
class AgentConfig:
    agent_a_trust: float = 0.90
    agent_b_trust: float = 0.65
    agent_c_trust: float = 0.45   # social / opinion – lowest
    min_evidence_confidence: float = 0.40


@dataclass
class LearningConfig:
    # Adaptive trust learning
    trust_min_samples: int = 3
    max_source_trust_adjustment: float = 0.20
    max_agent_trust_adjustment: float = 0.12
    automatic_positive_weight: float = 0.35
    user_positive_weight: float = 1.0
    user_negative_weight: float = 1.5


@dataclass
class DecisionConfig:
    # Similarity between draft and evidence to count as VERIFIED
    verified_similarity_threshold: float = 0.75
    # Similarity below which to count as CONFLICTING (not just UPDATED)
    conflict_threshold: float = 0.35
    # Minimum trust score for UPDATED commit
    update_min_trust: float = 0.55
    # Minimum similarity between draft and evidence to allow UPDATED promotion.
    # Prevents general articles (e.g. country overview) from replacing a specific
    # answer (e.g. "Berlin") just because agent trust is high.
    update_min_similarity: float = 0.20
    # Strong relation-aware evidence can verify or update even when cosine
    # similarity is low against a longer snippet, but it still needs a high bar.
    relation_supported_min_score: float = 0.75
    # Current-state questions (CEO now, stock price today, live score) require
    # fresher evidence than static facts. Freshness_score comes from the
    # evidence processor brackets in evidence/processor.py.
    current_min_freshness_score: float = 0.75
    current_stale_penalty_multiplier: float = 0.35
    current_indicator_bonus: float = 0.08


@dataclass
class CommunityConfig:
    """Thresholds for community verification voting."""
    pending_min_votes: int = 1       # show COMMUNITY_PENDING after 1st vote
    soft_verified_votes: int = 3     # SOFT_VERIFIED after 3 positive votes
    verified_votes: int = 5          # COMMUNITY_VERIFIED after 5 positive votes
    conflict_ratio: float = 0.40     # if worked_ratio < 40% → CONFLICTING
    store_path: str = ""   # resolved to VOLTA_DATA_DIR at startup
    cache_ttl_verified: int = 2_592_000   # 30 days for community verified answers


@dataclass
class APIConfig:
    """
    External API keys and endpoints.
    Set these via environment variables or .env file.
    Keys default to empty string — system gracefully falls back to DDG if missing.
    """
    # Stock / Finance
    alpha_vantage_key: str = ""      # https://www.alphavantage.co (free, 25 calls/day)
    twelve_data_key: str = ""        # https://twelvedata.com (free, 800 calls/day)

    # Sports / Cricket
    cric_api_key: str = ""           # https://cricapi.com (free, 100 calls/day)

    # Sports — multi-sport live scores (baseball, basketball, NFL, soccer, hockey)
    apisports_key: str = ""          # https://api-sports.io (free, 100 calls/day per sport)

    # News
    gnews_api_key: str = ""          # https://gnews.io (free, 100 calls/day)
    newsapi_key: str = ""            # https://newsapi.org (free, 100 calls/day)

    # Web Search — general fallback (replaces DuckDuckGo)
    brave_search_key: str = ""       # https://api.search.brave.com (paid now)
    tavily_api_key: str = ""         # https://app.tavily.com (free, 1000/month, no card)

    # Social / Opinion sources — Agent C
    twitter_bearer_token: str = ""   # https://developer.twitter.com ($100/month Basic plan)
    youtube_api_key: str = ""        # https://console.cloud.google.com (free, 10k calls/day)
    # Reddit and HackerNews need no key — public JSON APIs

    # LLM Fallback Tier 2
    cerebras_api_key: str = ""       # https://cloud.cerebras.ai (free preview)

    # Alerting — Telegram Bot
    telegram_bot_token: str = ""     # @BotFather → /newbot
    telegram_chat_id: str = ""       # @userinfobot → your numeric ID


@dataclass
class SystemConfig:
    cache: CacheConfig = field(default_factory=CacheConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    reliability: ReliabilityConfig = field(default_factory=ReliabilityConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    community: CommunityConfig = field(default_factory=CommunityConfig)
    api: APIConfig = field(default_factory=APIConfig)

    # Production-safe defaults: override via VOLTA_DEBUG=1 / VOLTA_LOG_LEVEL=DEBUG
    debug: bool = False
    log_level: str = "INFO"
    support_trace_enabled: bool = False
    redis_url: str = ""
    feedback_store_path: str = ""   # resolved to VOLTA_DATA_DIR at startup
    trust_store_path: str = ""      # resolved to VOLTA_DATA_DIR at startup
    drift_store_path: str = ""      # resolved to VOLTA_DATA_DIR at startup
    state_store_path: str = ""      # resolved to VOLTA_DATA_DIR at startup
    # Declared here so type-checkers and dataclasses.fields() can see them;
    # actual values are set from env vars below.
    data_dir: str = ""
    user_db_path: str = ""
    background_refresh_interval: int = 60  # seconds
    cold_start_prewarm_enabled: bool = True
    async_worker_max_concurrency: int = 4


# Singleton — import this everywhere
CONFIG = SystemConfig()

# ---------------------------------------------------------------------------
# Auto-load from environment
# ---------------------------------------------------------------------------
import os as _os

# ── Persistent data directory ────────────────────────────────────────────────
# All VOLTA files (SQLite DBs, JSONL logs) live here.
# Default: <project_root>/data/  (sits next to pipeline.py, always writable)
# Override via VOLTA_DATA_DIR env var for production:
#   VOLTA_DATA_DIR=/var/data/volta
_default_data_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data")
_data_dir = _os.path.expanduser(
    _os.getenv("VOLTA_DATA_DIR", _default_data_dir)
)
_os.makedirs(_data_dir, exist_ok=True)

# Populate the declared fields (no dynamic attributes — keeps dataclasses.fields() accurate)
CONFIG.data_dir                     = _data_dir
CONFIG.user_db_path                 = _os.path.join(_data_dir, "volta_users.db")

# Wire storage paths to the persistent directory
CONFIG.feedback_store_path          = _os.path.join(_data_dir, "volta_feedback.jsonl")
CONFIG.trust_store_path             = _os.path.join(_data_dir, "volta_trust.db")
CONFIG.drift_store_path             = _os.path.join(_data_dir, "volta_drift.jsonl")
CONFIG.state_store_path             = _os.path.join(_data_dir, "volta_state.db")
CONFIG.community.store_path         = _os.path.join(_data_dir, "volta_community.jsonl")

# ── API keys ─────────────────────────────────────────────────────────────────
CONFIG.api.alpha_vantage_key = _os.getenv("ALPHA_VANTAGE_KEY", "")
CONFIG.api.twelve_data_key   = _os.getenv("TWELVE_DATA_KEY", "")
CONFIG.api.cric_api_key      = _os.getenv("CRIC_API_KEY", "")
CONFIG.api.apisports_key     = _os.getenv("APISPORTS_KEY", "")
CONFIG.api.gnews_api_key     = _os.getenv("GNEWS_API_KEY", "")
CONFIG.api.newsapi_key       = _os.getenv("NEWSAPI_KEY", "")
CONFIG.api.brave_search_key      = _os.getenv("BRAVE_SEARCH_KEY", "")
CONFIG.api.tavily_api_key        = _os.getenv("TAVILY_API_KEY", "")
CONFIG.api.twitter_bearer_token  = _os.getenv("TWITTER_BEARER_TOKEN", "")
CONFIG.api.youtube_api_key       = _os.getenv("YOUTUBE_API_KEY", "")
CONFIG.api.cerebras_api_key      = _os.getenv("CEREBRAS_API_KEY", "")
CONFIG.api.telegram_bot_token    = _os.getenv("TELEGRAM_BOT_TOKEN", "")
CONFIG.api.telegram_chat_id      = _os.getenv("TELEGRAM_CHAT_ID", "")
CONFIG.redis_url                = _os.getenv("VOLTA_REDIS_URL", _os.getenv("REDIS_URL", "")).strip()

# ── Runtime reliability knobs ───────────────────────────────────────────────
CONFIG.reliability.rate_limit_window_seconds = int(
    _os.getenv("VOLTA_RATE_LIMIT_WINDOW_SECONDS", CONFIG.reliability.rate_limit_window_seconds)
)
CONFIG.reliability.default_requests_per_window = int(
    _os.getenv("VOLTA_RATE_LIMIT_DEFAULT", CONFIG.reliability.default_requests_per_window)
)
CONFIG.reliability.extended_requests_per_window = int(
    _os.getenv("VOLTA_RATE_LIMIT_EXTENDED", CONFIG.reliability.extended_requests_per_window)
)
CONFIG.reliability.verified_requests_per_window = int(
    _os.getenv("VOLTA_RATE_LIMIT_VERIFIED", CONFIG.reliability.verified_requests_per_window)
)
CONFIG.reliability.http_retry_attempts = int(
    _os.getenv("VOLTA_HTTP_RETRY_ATTEMPTS", CONFIG.reliability.http_retry_attempts)
)
CONFIG.reliability.http_initial_backoff_seconds = float(
    _os.getenv("VOLTA_HTTP_INITIAL_BACKOFF_SECONDS", CONFIG.reliability.http_initial_backoff_seconds)
)
CONFIG.reliability.http_max_backoff_seconds = float(
    _os.getenv("VOLTA_HTTP_MAX_BACKOFF_SECONDS", CONFIG.reliability.http_max_backoff_seconds)
)
CONFIG.model.grounding_context_limit = int(
    _os.getenv("VOLTA_GROUNDING_CONTEXT_LIMIT", CONFIG.model.grounding_context_limit)
)
CONFIG.model.consensus_candidate_count = int(
    _os.getenv("VOLTA_CONSENSUS_CANDIDATES", CONFIG.model.consensus_candidate_count)
)
CONFIG.model.consensus_force_verify_threshold = float(
    _os.getenv("VOLTA_CONSENSUS_VERIFY_THRESHOLD", CONFIG.model.consensus_force_verify_threshold)
)
CONFIG.learning.trust_min_samples = int(
    _os.getenv("VOLTA_TRUST_MIN_SAMPLES", CONFIG.learning.trust_min_samples)
)
CONFIG.learning.max_source_trust_adjustment = float(
    _os.getenv("VOLTA_MAX_SOURCE_TRUST_ADJUSTMENT", CONFIG.learning.max_source_trust_adjustment)
)
CONFIG.learning.max_agent_trust_adjustment = float(
    _os.getenv("VOLTA_MAX_AGENT_TRUST_ADJUSTMENT", CONFIG.learning.max_agent_trust_adjustment)
)
CONFIG.decision.current_min_freshness_score = float(
    _os.getenv("VOLTA_CURRENT_MIN_FRESHNESS_SCORE", CONFIG.decision.current_min_freshness_score)
)
CONFIG.decision.current_stale_penalty_multiplier = float(
    _os.getenv("VOLTA_CURRENT_STALE_PENALTY", CONFIG.decision.current_stale_penalty_multiplier)
)
CONFIG.decision.current_indicator_bonus = float(
    _os.getenv("VOLTA_CURRENT_INDICATOR_BONUS", CONFIG.decision.current_indicator_bonus)
)
CONFIG.cold_start_prewarm_enabled = _os.getenv(
    "VOLTA_COLD_START_PREWARM_ENABLED",
    str(CONFIG.cold_start_prewarm_enabled),
).lower() not in {"0", "false", "no"}
CONFIG.async_worker_max_concurrency = int(
    _os.getenv("VOLTA_ASYNC_WORKER_MAX_CONCURRENCY", CONFIG.async_worker_max_concurrency)
)

# Debug / log level — opt-in for development, safe-off by default
CONFIG.debug = _os.getenv("VOLTA_DEBUG", "0").strip().lower() in {"1", "true", "yes"}
CONFIG.log_level = _os.getenv("VOLTA_LOG_LEVEL", CONFIG.log_level).upper()
CONFIG.support_trace_enabled = _os.getenv(
    "VOLTA_SUPPORT_TRACE",
    "1" if CONFIG.debug else "0",
).strip().lower() in {"1", "true", "yes"}
