"""
Trend Signal Combiner
─────────────────────
Merges two independent signal sources into one unified attention score:

  Source A: Google Trends (pytrends)
    → Captures PUBLIC ATTENTION — what humans are searching right now
    → Early: spikes BEFORE price moves
    → Weight: 30%

  Source B: CoinGecko Market Data (price + volume change)
    → Captures MARKET REALITY — what the price is actually doing
    → Confirms: price is moving in line with attention
    → Weight: 70%

SIGNAL FORMULA
──────────────
  combined = (market_signal × 0.70) + (trend_signal × 0.30)

  Where:
    market_signal = 24h price change normalized to [-1, +1]  (÷10%)
    trend_signal  = velocity × 0.60 + relative_level × 0.40

WHY THESE WEIGHTS?
──────────────────
  - Market signal is ground truth — price is the final arbiter
  - Trends signal is predictive but noisy — useful for confirmation
  - 70/30 prevents false signals from pure search hype (GameStop effect)

USAGE
─────
  from volta.finance.intelligence.trend_signal import TREND_SIGNAL

  result = await TREND_SIGNAL.get_combined_signal("BTC")
  # {
  #   "symbol": "BTC",
  #   "combined_signal": +0.23,     ← main output: -1 to +1
  #   "market_signal": +0.30,       ← CoinGecko component
  #   "trend_signal": +0.05,        ← Google Trends component
  #   "price": 65000.0,
  #   "change_24h_pct": 3.0,
  #   "trend_score": 72.0,          ← raw Google 0-100 score
  #   "trend_velocity": +0.12,
  #   "interpretation": "bullish",
  #   "confidence": "medium",
  # }

INTERPRETATION THRESHOLDS
──────────────────────────
  combined_signal:
    > +0.30  → strong bullish
    > +0.10  → mild bullish
    > -0.10  → neutral
    > -0.30  → mild bearish
    else     → strong bearish

  confidence (based on agreement between sources):
    Both agree, signal > 0.10  → "high"
    One signal present         → "medium"
    Signals conflict           → "low"
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

logger = logging.getLogger("volta.finance.trend_signal")

# ── Weights ───────────────────────────────────────────────────────────────────
_MARKET_WEIGHT = 0.70
_TRENDS_WEIGHT = 0.30

# ── Interpretation thresholds ─────────────────────────────────────────────────
_THRESHOLDS = [
    (+0.30, "strong bullish"),
    (+0.10, "mild bullish"),
    (-0.10, "neutral"),
    (-0.30, "mild bearish"),
]


def _interpret(signal: float) -> str:
    for threshold, label in _THRESHOLDS:
        if signal >= threshold:
            return label
    return "strong bearish"


def _confidence(market: Optional[float], trend: Optional[float]) -> str:
    """Assess signal confidence based on source agreement."""
    if market is None and trend is None:
        return "none"
    if market is None or trend is None:
        return "low"

    # Check agreement: both non-zero and same direction?
    if abs(market) < 0.05 and abs(trend) < 0.05:
        return "low"   # Both near zero — not meaningful

    same_direction = (market > 0) == (trend > 0)
    combined_strength = abs(market * _MARKET_WEIGHT + trend * _TRENDS_WEIGHT)

    if same_direction and combined_strength > 0.15:
        return "high"
    elif same_direction:
        return "medium"
    else:
        return "low"   # Sources conflict


class TrendSignalCombiner:
    """
    Combines Google Trends + CoinGecko signals for a given asset symbol.
    Requires a running CryptoCollector and TrendsCollector instance to function.

    Call `set_collectors()` after engine starts to wire them up.
    """

    def __init__(self):
        self._crypto_collector = None
        self._trends_collector = None

    def set_collectors(self, crypto_collector, trends_collector) -> None:
        """Wire in the running collector instances from the engine."""
        self._crypto_collector = crypto_collector
        self._trends_collector = trends_collector

    async def get_combined_signal(self, symbol: str) -> Optional[dict]:
        """
        Compute the unified trend + market signal for one asset symbol.

        Returns a signal dict, or None if no data available.
        This is an async call — fetches live data from both sources.
        """
        sym = symbol.upper()

        # ── Fetch market signal (CoinGecko) ───────────────────────────────────
        market_data: Optional[dict] = None
        market_signal: Optional[float] = None

        if self._crypto_collector is not None:
            try:
                loop = asyncio.get_event_loop()
                market_data = await loop.run_in_executor(
                    None, self._crypto_collector.get_price_signal, sym
                )
                if market_data:
                    market_signal = market_data["market_signal"]
            except Exception as exc:
                logger.warning(f"Market signal fetch failed for {sym}: {exc}")

        # ── Fetch trends signal (Google Trends) ───────────────────────────────
        trend_data: Optional[dict] = None
        trend_signal_val: Optional[float] = None

        if self._trends_collector is not None and self._trends_collector.is_enabled:
            try:
                trend_data = await self._trends_collector.get_attention_score(sym)
                if trend_data:
                    trend_signal_val = trend_data["signal"]
            except Exception as exc:
                logger.warning(f"Trends signal fetch failed for {sym}: {exc}")

        # ── Combine ───────────────────────────────────────────────────────────
        if market_signal is None and trend_signal_val is None:
            return None

        # Use 0 for missing source (degrades gracefully)
        ms = market_signal  if market_signal  is not None else 0.0
        ts = trend_signal_val if trend_signal_val is not None else 0.0

        # Adjust weights if only one source available
        if market_signal is None:
            combined = ts
        elif trend_signal_val is None:
            combined = ms
        else:
            combined = ms * _MARKET_WEIGHT + ts * _TRENDS_WEIGHT

        combined = round(combined, 4)

        result: dict = {
            "symbol":           sym,
            "combined_signal":  combined,
            "market_signal":    market_signal,
            "trend_signal":     trend_signal_val,
            "interpretation":   _interpret(combined),
            "confidence":       _confidence(market_signal, trend_signal_val),
        }

        # Enrich with raw data fields if available
        if market_data:
            result.update({
                "price":          market_data["price"],
                "change_24h_pct": market_data["change_24h_pct"],
                "volume_24h":     market_data["volume_24h"],
                "market_cap":     market_data["market_cap"],
            })

        if trend_data:
            result.update({
                "trend_score":    trend_data.get("score"),
                "trend_velocity": trend_data.get("velocity"),
                "trend_relative": trend_data.get("relative"),
                "trend_keyword":  trend_data.get("keyword"),
            })

        return result

    async def get_batch_signals(self, symbols: list[str]) -> dict[str, dict]:
        """
        Compute combined signals for multiple symbols concurrently.
        Returns dict of symbol → signal dict (omits symbols with no data).
        """
        tasks = [self.get_combined_signal(sym) for sym in symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        output: dict[str, dict] = {}
        for sym, res in zip(symbols, results):
            if isinstance(res, Exception):
                logger.warning(f"Signal error for {sym}: {res}")
            elif res is not None:
                output[sym] = res

        return output

    def explain(self, signal_dict: dict) -> str:
        """
        Returns a human-readable explanation of a combined signal.
        Suitable for the dashboard 'why' panel.
        """
        sym        = signal_dict.get("symbol", "?")
        combined   = signal_dict.get("combined_signal", 0.0)
        market_s   = signal_dict.get("market_signal")
        trend_s    = signal_dict.get("trend_signal")
        interpret  = signal_dict.get("interpretation", "neutral")
        confidence = signal_dict.get("confidence", "low")
        change_24h = signal_dict.get("change_24h_pct", 0.0)
        t_score    = signal_dict.get("trend_score")
        t_vel      = signal_dict.get("trend_velocity")

        lines = [f"[{sym}] Combined signal: {combined:+.3f} → {interpret.upper()} ({confidence} confidence)"]

        if market_s is not None:
            lines.append(
                f"  Market (CoinGecko): {market_s:+.3f} "
                f"[24h change: {change_24h:+.2f}%] — weight 70%"
            )

        if trend_s is not None and t_score is not None:
            vel_dir = "rising" if (t_vel or 0) > 0 else "falling"
            lines.append(
                f"  Attention (Google Trends): {trend_s:+.3f} "
                f"[score {t_score:.0f}/100, {vel_dir}] — weight 30%"
            )
        elif trend_s is None:
            lines.append("  Attention (Google Trends): unavailable (pytrends not installed or rate limited)")

        agreement = ""
        if market_s is not None and trend_s is not None:
            if (market_s > 0) == (trend_s > 0):
                agreement = "✓ Sources AGREE"
            else:
                agreement = "⚠ Sources CONFLICT — confidence reduced"
        if agreement:
            lines.append(f"  {agreement}")

        return "\n".join(lines)


# ── Singleton ─────────────────────────────────────────────────────────────────
TREND_SIGNAL = TrendSignalCombiner()
