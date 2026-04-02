"""
Feature Engineer
─────────────────
Combines ALL data sources into one standardized feature vector for the ML model.

FEATURE GROUPS (total ~55 features)
─────────────────────────────────────
  Group A — Technical Analysis (30 features)
    price momentum, RSI, MACD, Bollinger, ATR, volume, trend position
    → from price_history + technical_analysis.py

  Group B — Fundamental Data (8 features)
    P/E, growth, analyst upside, margins, short interest, composite score
    → from fundamental_collector.py

  Group C — Sentiment (5 features)
    news sentiment, reddit sentiment, trends score, trends velocity, source count
    → from recent MappedEvents in the signal pipeline

  Group D — Market Context (5 features)
    asset class, market regime, time-of-day features, volatility regime
    → from engine state

  Group E — Self-Improvement (7 features)
    historical win rate for this event type, base rate, accuracy, signal age
    → from knowledge_graph.py base rates

DESIGN PRINCIPLES
──────────────────
  1. All features are float (no categoricals) — XGBoost handles this natively
  2. Missing values → 0.0 (neutral/unknown rather than error)
  3. Feature names are fixed and ordered — model must match training schema
  4. No lookahead — features use only data available at prediction time

USAGE
──────
  from volta.finance.intelligence.feature_engineer import FEATURE_ENG

  vec = FEATURE_ENG.build(
      symbol       = "AAPL",
      ta_features  = ta_dict,          # from TA.compute(df)
      fundamentals = fund_dict,        # from FundamentalCollector.get(symbol)
      sentiment    = 0.35,             # aggregated from events
      event_type   = "earnings_beat",
      regime       = MarketRegime.MOMENTUM,
      base_rate    = 0.62,             # from KnowledgeGraph
  )
  # Returns {"feature_name": float, ...} — ordered dict
"""

from __future__ import annotations

import datetime
import logging
from typing import Optional

from ..models import AssetClass, EventType, MarketRegime

logger = logging.getLogger("volta.finance.features")

# ── Fixed feature schema ───────────────────────────────────────────────────────
# This list defines the ORDER of features. Must match training schema exactly.
FEATURE_NAMES: list[str] = [
    # ── Group A: Technical Analysis ──────────────────────────────────────────
    "ta_rsi_14",
    "ta_rsi_2",
    "ta_rsi_overbought",
    "ta_rsi_oversold",
    "ta_macd_hist",
    "ta_macd_bullish",
    "ta_macd_cross_up",
    "ta_macd_cross_down",
    "ta_mom_1d",
    "ta_mom_5d",
    "ta_mom_21d",
    "ta_bb_pos",
    "ta_bb_squeeze",
    "ta_atr_pct",
    "ta_volatility_21d",
    "ta_volume_ratio",
    "ta_volume_spike",
    "ta_obv_trend",
    "ta_pv_confirm",
    "ta_stoch_k",
    "ta_stoch_overbought",
    "ta_stoch_oversold",
    "ta_williams_r",
    "ta_price_vs_sma20",
    "ta_price_vs_sma50",
    "ta_price_vs_sma200",
    "ta_golden_cross",
    "ta_position_52w",
    "ta_pct_from_52w_high",
    "ta_range_5d_pct",

    # ── Group B: Fundamentals ────────────────────────────────────────────────
    "fund_pe_trailing",
    "fund_pe_forward",
    "fund_revenue_growth",
    "fund_earnings_growth",
    "fund_earnings_surprise",
    "fund_analyst_upside",
    "fund_short_float",
    "fund_fundamental_score",

    # ── Group C: Sentiment ────────────────────────────────────────────────────
    "sent_aggregated",
    "sent_news",
    "sent_reddit",
    "sent_trend_score_norm",
    "sent_trend_velocity",
    "sent_source_count",

    # ── Group D: Market Context ────────────────────────────────────────────────
    "ctx_is_crypto",
    "ctx_regime_momentum",
    "ctx_regime_volatile",
    "ctx_hour_sin",
    "ctx_hour_cos",

    # ── Group E: Self-Improvement / Historical ──────────────────────────────
    "hist_base_rate",
    "hist_event_win_rate",
    "hist_accuracy_score",
    "hist_model_confidence",
    "hist_novelty",
    "hist_magnitude",
    "hist_source_tier",
]

# Normalization limits for P/E (to prevent extreme values exploding XGBoost splits)
_PE_MAX = 200.0
_PE_MIN = 0.0


class FeatureEngineer:
    """
    Builds the feature vector for a single prediction call.
    All inputs are optional — missing data is safely defaulted to 0.
    """

    def build(
        self,
        symbol:          str,
        asset_class:     AssetClass              = AssetClass.STOCK,
        ta_features:     Optional[dict]          = None,
        fundamentals:    Optional[dict]          = None,
        sentiment:       float                   = 0.0,
        news_sentiment:  float                   = 0.0,
        reddit_sentiment:float                   = 0.0,
        trend_score:     float                   = 0.0,
        trend_velocity:  float                   = 0.0,
        source_count:    int                     = 1,
        event_type:      str                     = "general_news",
        magnitude:       float                   = 0.5,
        novelty:         float                   = 0.5,
        source_tier:     float                   = 0.5,   # 0=tier3, 0.5=tier2, 1=tier1
        regime:          MarketRegime            = MarketRegime.CALM,
        base_rate:       float                   = 0.5,
        event_win_rate:  float                   = 0.5,
        accuracy_score:  float                   = 0.5,
        model_confidence:float                   = 0.5,
    ) -> dict[str, float]:
        """
        Builds a complete feature dict (keys = FEATURE_NAMES, values = float).
        Safe to call with partial data — all groups degrade gracefully.
        """
        ta   = ta_features   or {}
        fund = fundamentals  or {}

        # Group A: Technical Analysis
        group_a = {
            "ta_rsi_14":          ta.get("rsi_14",          50.0) / 100.0,  # normalize 0-1
            "ta_rsi_2":           ta.get("rsi_2",           50.0) / 100.0,
            "ta_rsi_overbought":  ta.get("rsi_overbought",   0.0),
            "ta_rsi_oversold":    ta.get("rsi_oversold",     0.0),
            "ta_macd_hist":       ta.get("macd_hist",        0.0),
            "ta_macd_bullish":    ta.get("macd_bullish",     0.0),
            "ta_macd_cross_up":   ta.get("macd_cross_up",    0.0),
            "ta_macd_cross_down": ta.get("macd_cross_down",  0.0),
            "ta_mom_1d":          ta.get("mom_1d",           0.0),
            "ta_mom_5d":          ta.get("mom_5d",           0.0),
            "ta_mom_21d":         ta.get("mom_21d",          0.0),
            "ta_bb_pos":          ta.get("bb_pos",           0.5),
            "ta_bb_squeeze":      ta.get("bb_squeeze",       0.0),
            "ta_atr_pct":         ta.get("atr_pct",          0.02),
            "ta_volatility_21d":  ta.get("volatility_21d",  0.0),
            "ta_volume_ratio":    ta.get("volume_ratio",     1.0),
            "ta_volume_spike":    ta.get("volume_spike",     0.0),
            "ta_obv_trend":       ta.get("obv_trend",        0.0),
            "ta_pv_confirm":      ta.get("pv_confirm",       0.0),
            "ta_stoch_k":         ta.get("stoch_k",          50.0) / 100.0,
            "ta_stoch_overbought":ta.get("stoch_overbought", 0.0),
            "ta_stoch_oversold":  ta.get("stoch_oversold",   0.0),
            "ta_williams_r":      (ta.get("williams_r",     -50.0) + 100) / 100.0,  # 0-1
            "ta_price_vs_sma20":  ta.get("price_vs_sma20",  0.0),
            "ta_price_vs_sma50":  ta.get("price_vs_sma50",  0.0),
            "ta_price_vs_sma200": ta.get("price_vs_sma200", 0.0),
            "ta_golden_cross":    ta.get("golden_cross",    0.0),
            "ta_position_52w":    ta.get("position_52w",    0.5),
            "ta_pct_from_52w_high": ta.get("pct_from_52w_high", 0.0),
            "ta_range_5d_pct":    ta.get("range_5d_pct",   0.0),
        }

        # Group B: Fundamentals — normalize P/E to 0-1
        raw_pe_t = fund.get("pe_trailing", 0.0) or 0.0
        raw_pe_f = fund.get("pe_forward",  0.0) or 0.0
        group_b = {
            "fund_pe_trailing":       min(raw_pe_t, _PE_MAX) / _PE_MAX,
            "fund_pe_forward":        min(raw_pe_f, _PE_MAX) / _PE_MAX,
            "fund_revenue_growth":    min(max(fund.get("revenue_growth",  0.0), -1.0), 2.0),
            "fund_earnings_growth":   min(max(fund.get("earnings_growth", 0.0), -1.0), 2.0),
            "fund_earnings_surprise": min(max(fund.get("earnings_surprise",0.0),-1.0), 1.0),
            "fund_analyst_upside":    min(max(fund.get("analyst_upside",  0.0), -0.5), 0.5),
            "fund_short_float":       min(fund.get("short_float", 0.0), 1.0),
            "fund_fundamental_score": fund.get("fundamental_score", 0.5),
        }

        # Group C: Sentiment
        group_c = {
            "sent_aggregated":        max(-1.0, min(1.0, sentiment)),
            "sent_news":              max(-1.0, min(1.0, news_sentiment)),
            "sent_reddit":            max(-1.0, min(1.0, reddit_sentiment)),
            "sent_trend_score_norm":  min(trend_score, 100.0) / 100.0,   # 0-1
            "sent_trend_velocity":    max(-1.0, min(1.0, trend_velocity)),
            "sent_source_count":      min(float(source_count), 20.0) / 20.0,
        }

        # Group D: Market Context
        now    = datetime.datetime.utcnow()
        hour   = now.hour + now.minute / 60.0
        import math
        group_d = {
            "ctx_is_crypto":         1.0 if asset_class == AssetClass.CRYPTO else 0.0,
            "ctx_regime_momentum":   1.0 if regime == MarketRegime.MOMENTUM else 0.0,
            "ctx_regime_volatile":   1.0 if regime in (MarketRegime.VOLATILE, MarketRegime.CHAOTIC) else 0.0,
            "ctx_hour_sin":          math.sin(2 * math.pi * hour / 24),
            "ctx_hour_cos":          math.cos(2 * math.pi * hour / 24),
        }

        # Group E: Self-Improvement / Historical
        group_e = {
            "hist_base_rate":        max(0.0, min(1.0, base_rate)),
            "hist_event_win_rate":   max(0.0, min(1.0, event_win_rate)),
            "hist_accuracy_score":   max(0.0, min(1.0, accuracy_score)),
            "hist_model_confidence": max(0.0, min(1.0, model_confidence)),
            "hist_novelty":          max(0.0, min(1.0, novelty)),
            "hist_magnitude":        max(0.0, min(1.0, magnitude)),
            "hist_source_tier":      max(0.0, min(1.0, source_tier)),
        }

        # Merge all groups in FEATURE_NAMES order
        all_features = {**group_a, **group_b, **group_c, **group_d, **group_e}

        # Return ordered dict matching FEATURE_NAMES exactly
        result = {}
        for name in FEATURE_NAMES:
            val = all_features.get(name, 0.0)
            result[name] = 0.0 if (not isinstance(val, (int, float))) else float(val)

        return result

    def to_array(self, feature_dict: dict[str, float]) -> "np.ndarray":
        """Convert feature dict to numpy array (for ML model input)."""
        import numpy as np
        return np.array([feature_dict.get(n, 0.0) for n in FEATURE_NAMES], dtype=np.float32)

    def feature_count(self) -> int:
        return len(FEATURE_NAMES)


# ── Singleton ─────────────────────────────────────────────────────────────────
FEATURE_ENG = FeatureEngineer()
