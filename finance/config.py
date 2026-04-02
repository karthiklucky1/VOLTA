"""
VOLTA Finance — Configuration
Reads from environment / .env file.
All keys are optional — collectors degrade gracefully when a key is missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Load .env from VOLTA root if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class FinanceConfig:
    # ── Broker (Alpaca) ───────────────────────────────────────────────────
    alpaca_key:        str = field(default_factory=lambda: os.getenv("ALPACA_API_KEY", ""))
    alpaca_secret:     str = field(default_factory=lambda: os.getenv("ALPACA_SECRET_KEY", ""))
    alpaca_base_url:   str = field(default_factory=lambda: os.getenv(
        "ALPACA_BASE_URL", "https://paper-api.alpaca.markets"  # paper by default
    ))
    alpaca_data_url:   str = "https://data.alpaca.markets"

    # ── Market data ───────────────────────────────────────────────────────
    finnhub_key:       str = field(default_factory=lambda: os.getenv("FINNHUB_API_KEY", ""))
    coingecko_key:     str = field(default_factory=lambda: os.getenv("COINGECKO_API_KEY", ""))
    alpha_vantage_key: str = field(default_factory=lambda: os.getenv("ALPHA_VANTAGE_KEY", ""))

    # ── News ──────────────────────────────────────────────────────────────
    newsapi_key:       str = field(default_factory=lambda: os.getenv("NEWSAPI_KEY", ""))

    # ── Social ────────────────────────────────────────────────────────────
    reddit_client_id:  str = field(default_factory=lambda: os.getenv("REDDIT_CLIENT_ID", ""))
    reddit_secret:     str = field(default_factory=lambda: os.getenv("REDDIT_CLIENT_SECRET", ""))
    reddit_user_agent: str = field(default_factory=lambda: os.getenv(
        "REDDIT_USER_AGENT", "VOLTA-Finance/1.0"
    ))

    # ── Scope ─────────────────────────────────────────────────────────────
    # Top N crypto by market cap to track
    crypto_top_n: int = 50
    # Stock watchlist (empty = use S&P 500 top 100)
    stock_watchlist: list[str] = field(default_factory=list)

    # ── Prediction horizons (hours) ───────────────────────────────────────
    horizons: list[int] = field(default_factory=lambda: [1, 24, 168])  # 1h, 1d, 1w

    # ── Vision / chart agent ──────────────────────────────────────────────
    visual_scan_interval_sec: int = 300
    visual_scan_cooldown_sec: int = 1800
    visual_max_symbols: int = 18

    # ── Risk controls ─────────────────────────────────────────────────────
    # Maximum fraction of portfolio per single trade
    max_position_pct: float = 0.05          # 5% max per position
    # Daily loss limit — system pauses if this is breached
    daily_loss_limit_pct: float = 0.02      # 2% max daily loss
    # Minimum expected-value score before flagging as "actionable"
    min_ev_threshold: float = 0.015         # 1.5% EV after costs
    # Minimum confidence before showing a signal
    min_confidence: float = 0.45
    enable_conformal: bool = field(default_factory=lambda: _env_bool("VOLTA_ENABLE_CONFORMAL", True))
    enable_graph_propagation: bool = field(default_factory=lambda: _env_bool("VOLTA_ENABLE_GRAPH_PROPAGATION", True))
    enable_order_flow: bool = field(default_factory=lambda: _env_bool("VOLTA_ENABLE_ORDER_FLOW", True))
    enable_foundation_adapter: bool = field(default_factory=lambda: _env_bool("VOLTA_ENABLE_FOUNDATION_ADAPTER", True))
    graph_max_propagation_peers: int = field(default_factory=lambda: int(os.getenv("VOLTA_GRAPH_MAX_PEERS", "3")))
    tsfm_backend: str = field(default_factory=lambda: os.getenv("VOLTA_TSFM_BACKEND", "surrogate").strip().lower() or "surrogate")

    # ── Database ──────────────────────────────────────────────────────────
    db_path: str = field(default_factory=lambda: str(
        Path(__file__).resolve().parent.parent / "data" / "volta_finance.db"
    ))

    def has_alpaca(self) -> bool:
        return bool(self.alpaca_key and self.alpaca_secret)

    def has_finnhub(self) -> bool:
        return bool(self.finnhub_key)

    def has_reddit(self) -> bool:
        return bool(self.reddit_client_id and self.reddit_secret)

    def is_paper_mode(self) -> bool:
        return "paper" in self.alpaca_base_url


FINANCE_CONFIG = FinanceConfig()
