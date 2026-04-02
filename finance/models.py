"""
VOLTA Finance — Core Data Models
All data flowing through the system uses these dataclasses.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ── Enums ─────────────────────────────────────────────────────────────────────

class AssetClass(str, Enum):
    CRYPTO  = "crypto"
    STOCK   = "stock"
    FOREX   = "forex"

class EventType(str, Enum):
    EARNINGS_BEAT       = "earnings_beat"
    EARNINGS_MISS       = "earnings_miss"
    GUIDANCE_RAISE      = "guidance_raise"
    GUIDANCE_CUT        = "guidance_cut"
    REGULATORY_APPROVE  = "regulatory_approve"
    REGULATORY_REJECT   = "regulatory_reject"
    HACK_EXPLOIT        = "hack_exploit"
    ETF_FILING          = "etf_filing"
    ETF_APPROVAL        = "etf_approval"
    PARTNERSHIP         = "partnership"
    LAYOFFS             = "layoffs"
    BUYBACK             = "buyback"
    DILUTION            = "dilution"
    MACRO_SHOCK         = "macro_shock"
    PRICE_CUT           = "price_cut"
    WHALE_MOVEMENT      = "whale_movement"
    SENTIMENT_SPIKE     = "sentiment_spike"
    MANAGEMENT_CHANGE   = "management_change"
    PRICE_ACTION        = "price_action"
    VISUAL_PATTERN      = "visual_pattern"
    GENERAL_NEWS        = "general_news"

class SourceTier(int, Enum):
    TIER_1 = 1   # SEC filings, exchange announcements, primary market data
    TIER_2 = 2   # Finnhub, Reuters, Bloomberg, major crypto news
    TIER_3 = 3   # Reddit, Twitter/X, blogs, unverified posts

class SignalBias(str, Enum):
    BULLISH  = "bullish"
    BEARISH  = "bearish"
    NEUTRAL  = "neutral"

class SignalState(str, Enum):
    PENDING   = "pending"    # Generated, awaiting user approval
    APPROVED  = "approved"   # User approved — sent to broker
    REJECTED  = "rejected"   # User rejected
    EXECUTED  = "executed"   # Broker confirmed execution
    EXPIRED   = "expired"    # Horizon passed without approval
    CANCELLED = "cancelled"  # Cancelled by risk controls

class MarketRegime(str, Enum):
    MOMENTUM     = "momentum"      # Trending — moves tend to extend
    MEAN_REVERT  = "mean_revert"   # Range-bound — fades tend to work
    VOLATILE     = "volatile"      # High VIX / fear regime
    CHAOTIC      = "chaotic"       # Unpredictable — reduce all confidence
    CALM         = "calm"          # Low volatility, mixed signals


# ── Raw events from collectors ─────────────────────────────────────────────────

@dataclass
class RawEvent:
    """A single normalized event from any collector."""
    event_id:    str
    source:      str                    # e.g. "finnhub", "reddit", "gdelt"
    source_tier: SourceTier
    timestamp:   datetime.datetime
    title:       str
    text:        str
    url:         str                    = ""
    raw:         dict[str, Any]         = field(default_factory=dict)


@dataclass
class PriceSnapshot:
    """Current price and key stats for a single asset."""
    symbol:         str
    asset_class:    AssetClass
    price:          float
    change_1h_pct:  float               = 0.0
    change_24h_pct: float               = 0.0
    volume_24h:     float               = 0.0
    market_cap:     float               = 0.0
    timestamp:      datetime.datetime   = field(default_factory=datetime.datetime.utcnow)


# ── Mapped events (after asset linking) ───────────────────────────────────────

@dataclass
class AssetMatch:
    """A candidate asset link produced by the asset mapper."""
    symbol:      str
    asset_class: AssetClass
    confidence:  float      # 0.0–1.0

@dataclass
class MappedEvent:
    """A RawEvent after it has been linked to an asset and event type extracted."""
    event_id:       str
    raw_event:      RawEvent
    symbol:         str                 # e.g. "BTC", "TSLA"
    asset_class:    AssetClass
    event_type:     EventType
    sentiment:      float               # -1.0 (bearish) to +1.0 (bullish)
    magnitude:      float               # 0.0 to 1.0 (how big is this event?)
    novelty:        float               # 0.0 to 1.0 (how new/unexpected?)
    source_tier:    SourceTier
    trust_score:    float               # 0.0 to 1.0 after VOLTA truth layer
    is_adversarial: bool                = False
    timestamp:      datetime.datetime   = field(default_factory=datetime.datetime.utcnow)


# ── Prediction signals ─────────────────────────────────────────────────────────

@dataclass
class PredictionSignal:
    """
    The core output of VOLTA Finance.
    Represents a directional prediction for one asset at one horizon.
    """
    signal_id:          str
    symbol:             str
    asset_class:        AssetClass
    horizon_hours:      int             # 1, 24, or 168

    # Direction
    bias:               SignalBias
    up_prob:            float           # 0.0 – 1.0
    down_prob:          float
    neutral_prob:       float
    confidence:         float           # overall confidence in the model output

    # Size estimate
    expected_move_pct:  float           # e.g. -2.1 means expected -2.1%
    move_ci_pct:        float           # ±confidence interval
    expected_value:     float           # EV in % after estimated trading cost

    # Context
    regime:             MarketRegime
    alpha_decay_hours:  float           # how many hours before signal is stale
    raw_confidence:     Optional[float] = None
    calibrated_confidence: Optional[float] = None
    conformal_interval_pct: list[float] = field(default_factory=list)
    coverage_guarantee_pct: Optional[float] = None
    calibration_set_size: int = 0
    is_conformal: bool = False
    top_drivers:        list[str]       = field(default_factory=list)
    modality_tags:      list[str]       = field(default_factory=list)
    conflicts:          list[str]       = field(default_factory=list)
    source_events:      list[str]       = field(default_factory=list)  # event_ids
    expert_weights:     dict[str, float] = field(default_factory=dict)
    expert_confidences: dict[str, float] = field(default_factory=dict)
    routing_regime:     str = ""
    routing_reason:     str = ""
    graph_context:      dict[str, Any] = field(default_factory=dict)
    order_flow:         dict[str, Any] = field(default_factory=dict)
    foundation_context: dict[str, Any] = field(default_factory=dict)

    # Lifecycle
    state:              SignalState     = SignalState.PENDING
    created_at:         datetime.datetime = field(default_factory=datetime.datetime.utcnow)
    approved_at:        Optional[datetime.datetime] = None
    executed_at:        Optional[datetime.datetime] = None

    # Self-improvement fields (filled in by reconciler)
    actual_move_pct:    Optional[float] = None
    was_correct:        Optional[bool]  = None
    reconciled_at:      Optional[datetime.datetime] = None

    def is_actionable(self, min_ev: float = 0.015, min_conf: float = 0.58) -> bool:
        return (
            self.expected_value >= min_ev
            and self.confidence >= min_conf
            and self.regime != MarketRegime.CHAOTIC
        )


# ── Paper trade ledger entry ───────────────────────────────────────────────────

@dataclass
class PaperTrade:
    """Records a simulated trade for backtesting / self-improvement."""
    trade_id:       str
    signal_id:      str
    symbol:         str
    asset_class:    AssetClass
    direction:      str                 # "long" or "short"
    entry_price:    float
    position_size:  float               # in USD
    entry_time:     datetime.datetime
    exit_price:     Optional[float]     = None
    exit_time:      Optional[datetime.datetime] = None
    pnl_usd:        Optional[float]     = None
    pnl_pct:        Optional[float]     = None
    exit_reason:    str                 = ""  # "horizon", "stop_loss", "take_profit"
