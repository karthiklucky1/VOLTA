"""
Google Trends Collector
───────────────────────
Uses the `pytrends` library (unofficial Google Trends API — no key needed)
to measure *public search attention* for tracked assets.

WHY THIS MATTERS
────────────────
Price moves FOLLOW human attention, not the other way around:

  Attention spikes  →  News coverage  →  Price moves

So Trends gives you an ~early signal before the market reacts.

WHAT WE MEASURE
───────────────
  - Trend score: current search volume (0–100 scale, Google-normalized)
  - Trend velocity: how fast search interest is rising/falling right now
  - Combined attention score: weighted mix of score + velocity

SIGNAL INTERPRETATION
─────────────────────
  > +0.20  → Strong rising attention  → Bullish momentum signal
  > +0.05  → Mild rising attention    → Weak bullish
  < -0.05  → Falling attention        → Neutral / bearish
  < -0.20  → Sharp attention drop     → Potential mean-revert

RATE LIMITING
─────────────
pytrends is an unofficial scraper — Google rate-limits heavily.
We query in batches of 5 keywords max, with 60s+ delays between calls.
Default: refresh every 15 minutes per batch.

OUTPUT
──────
Produces RawEvent objects with:
  source = "google_trends"
  source_tier = TIER_2
  sentiment = trend velocity score (-1 to +1)
  title = "Trend attention: {symbol} score={score} velocity={velocity:+.2f}"
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import time
from typing import Optional

from ..models import AssetClass, RawEvent, SourceTier
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.trends")

# ── Constants ─────────────────────────────────────────────────────────────────

# Seconds between full refresh cycles (15 minutes — respect rate limits)
_REFRESH_INTERVAL = 900

# Max keywords per pytrends request (hard limit = 5)
_BATCH_SIZE = 5

# Seconds to wait between batches (avoid 429 errors)
_INTER_BATCH_DELAY = 10

# Minimum trend score to emit a signal (0–100)
_MIN_SCORE_TO_EMIT = 5

# Keyword map: asset symbol → Google search keyword
# These are the terms humans actually search, not ticker symbols
_CRYPTO_KEYWORDS: dict[str, str] = {
    "BTC":  "bitcoin",
    "ETH":  "ethereum",
    "SOL":  "solana",
    "BNB":  "binance coin",
    "XRP":  "ripple XRP",
    "ADA":  "cardano",
    "DOGE": "dogecoin",
    "AVAX": "avalanche crypto",
    "DOT":  "polkadot crypto",
    "MATIC":"polygon crypto",
    "LINK": "chainlink crypto",
    "UNI":  "uniswap",
    "ATOM": "cosmos crypto",
    "LTC":  "litecoin",
    "BCH":  "bitcoin cash",
}

_STOCK_KEYWORDS: dict[str, str] = {
    "TSLA": "Tesla stock",
    "NVDA": "Nvidia stock",
    "AAPL": "Apple stock",
    "MSFT": "Microsoft stock",
    "AMZN": "Amazon stock",
    "GOOGL":"Google stock",
    "META": "Meta stock",
    "AMD":  "AMD stock",
    "NFLX": "Netflix stock",
    "COIN": "Coinbase stock",
    "MSTR": "MicroStrategy stock",
    "SPY":  "S&P 500 ETF",
    "QQQ":  "Nasdaq ETF",
}

# Combined keyword lookup: symbol → search term
_ALL_KEYWORDS: dict[str, str] = {**_CRYPTO_KEYWORDS, **_STOCK_KEYWORDS}


class TrendsCollector:
    """
    Polls Google Trends for tracked assets and emits attention-based signals.

    Usage:
        collector = TrendsCollector(event_queue)
        await collector.start()   # runs forever
    """

    def __init__(self, queue: asyncio.Queue, symbols: Optional[list[str]] = None):
        """
        Args:
            queue:   Shared event queue (RawEvent objects pushed here)
            symbols: Symbols to track. None = track all defaults.
        """
        self._queue = queue
        # Filter to only symbols we have keywords for
        if symbols:
            self._symbols = [s for s in symbols if s.upper() in _ALL_KEYWORDS]
        else:
            self._symbols = list(_ALL_KEYWORDS.keys())

        # Cache: symbol → last trend score (for velocity calculation)
        self._prev_scores: dict[str, float] = {}
        self._last_run_ts: float = 0.0
        self._enabled = False

    # ── Public API ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Run trends polling loop forever."""
        # Check pytrends is available
        try:
            from pytrends.request import TrendReq  # type: ignore
            self._enabled = True
            logger.info(f"TrendsCollector starting — tracking {len(self._symbols)} symbols")
        except ImportError:
            logger.warning(
                "pytrends not installed — Google Trends collector disabled. "
                "Install with: pip install pytrends"
            )
            return

        while True:
            try:
                await self._refresh_trends()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Trends refresh error: {exc}")

            await asyncio.sleep(_REFRESH_INTERVAL)

    async def get_attention_score(self, symbol: str) -> Optional[dict]:
        """
        One-shot: get current attention score for a symbol.
        Returns dict with keys: score, velocity, signal
        """
        sym = symbol.upper()
        keyword = _ALL_KEYWORDS.get(sym)
        if not keyword:
            return None

        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(
                None, self._fetch_single, sym, keyword
            )
            return result
        except Exception as exc:
            logger.warning(f"Single trends fetch failed for {sym}: {exc}")
            return None

    # ── Internal polling loop ──────────────────────────────────────────────────

    async def _refresh_trends(self) -> None:
        """Fetch all symbols in batches and push RawEvent objects to queue."""
        loop = asyncio.get_event_loop()
        symbols = self._symbols

        # Process in batches of _BATCH_SIZE
        for i in range(0, len(symbols), _BATCH_SIZE):
            batch_symbols = symbols[i : i + _BATCH_SIZE]
            batch_keywords = {s: _ALL_KEYWORDS[s] for s in batch_symbols}

            try:
                results = await loop.run_in_executor(
                    None, self._fetch_batch, batch_symbols, batch_keywords
                )
                for sym, data in results.items():
                    await self._emit_event(sym, data)

            except Exception as exc:
                logger.warning(f"Trends batch {i//5 + 1} error: {exc}")

            # Delay between batches to avoid rate limiting
            if i + _BATCH_SIZE < len(symbols):
                await asyncio.sleep(_INTER_BATCH_DELAY)

        self._last_run_ts = time.time()
        logger.debug(f"Trends refresh done — {len(symbols)} symbols processed")

    def _fetch_batch(
        self,
        symbols: list[str],
        keyword_map: dict[str, str],
    ) -> dict[str, dict]:
        """
        Synchronous pytrends fetch for a batch of up to 5 symbols.
        Returns dict: symbol → {score, velocity, keyword}
        """
        from pytrends.request import TrendReq  # type: ignore

        keywords = list(keyword_map.values())
        sym_list = list(keyword_map.keys())

        pytrends = TrendReq(
            hl="en-US",
            tz=0,
            timeout=(10, 25),   # (connect, read) timeout seconds
        )

        pytrends.build_payload(
            kw_list=keywords,
            cat=0,
            timeframe="now 7-d",   # last 7 days (hourly granularity)
            geo="",                 # worldwide
            gprop="",
        )

        df = pytrends.interest_over_time()

        results: dict[str, dict] = {}
        for sym, kw in zip(sym_list, keywords):
            if kw not in df.columns or df.empty:
                continue

            series = df[kw].dropna()
            if len(series) < 2:
                continue

            current_score = float(series.iloc[-1])
            # Velocity: compare last hour vs average of last 24 points
            recent_mean   = float(series.tail(24).mean())
            prev_score    = self._prev_scores.get(sym, recent_mean)

            # Velocity = normalized change from previous observation
            # Range: -1 (sharp drop) to +1 (sharp spike)
            delta = current_score - prev_score
            max_range = max(prev_score, 1.0)
            velocity = max(-1.0, min(1.0, delta / max_range))

            # Relative score: how high is current vs 7-day average?
            week_mean = float(series.mean())
            relative  = (current_score / max(week_mean, 1.0)) - 1.0  # 0 = at average
            relative  = max(-1.0, min(1.0, relative))

            # Store for next velocity calculation
            self._prev_scores[sym] = current_score

            results[sym] = {
                "score":    current_score,
                "velocity": velocity,
                "relative": relative,
                "keyword":  kw,
                # Combined attention signal:
                # 60% velocity (momentum) + 40% relative position (level)
                "signal":   round(velocity * 0.60 + relative * 0.40, 4),
            }

        return results

    def _fetch_single(self, symbol: str, keyword: str) -> Optional[dict]:
        """Single-symbol fetch (used by get_attention_score)."""
        result = self._fetch_batch([symbol], {symbol: keyword})
        return result.get(symbol)

    async def _emit_event(self, symbol: str, data: dict) -> None:
        """Push a RawEvent to the main event queue."""
        score    = data["score"]
        velocity = data["velocity"]
        signal   = data["signal"]

        if score < _MIN_SCORE_TO_EMIT:
            return   # Not enough search activity to be meaningful

        # Determine asset class
        asset_class: Optional[str] = None
        if symbol in _CRYPTO_KEYWORDS:
            asset_class = "crypto"
        elif symbol in _STOCK_KEYWORDS:
            asset_class = "stock"

        # Build descriptive title
        direction = "rising" if velocity > 0.05 else "falling" if velocity < -0.05 else "stable"
        title = (
            f"Google Trends: ${symbol} search attention {direction} "
            f"(score={score:.0f}/100, velocity={velocity:+.2f})"
        )

        event = RawEvent(
            event_id    = f"trends_{symbol}_{int(time.time())}",
            source      = "google_trends",
            source_tier = SourceTier.TIER_2,
            timestamp   = datetime.datetime.utcnow(),
            title       = title,
            text        = (
                f"Search interest for '{data['keyword']}' is at {score:.0f}/100 "
                f"(7-day average reference). "
                f"Asset ticker: ${symbol}. "
                f"Attention velocity: {velocity:+.2f} ({direction}). "
                f"Relative to weekly average: {data['relative']:+.2f}. "
                f"Combined attention signal: {signal:+.4f}."
            ),
            url         = f"https://trends.google.com/trends/explore?q={data['keyword'].replace(' ', '+')}",
            raw         = {
                "symbols_hint": [symbol],
                "raw_sentiment": signal,
                "trend_score":    score,
                "trend_velocity": velocity,
                "trend_relative": data["relative"],
                "trend_signal":   signal,
                "asset_class":    asset_class,
            },
        )
        await self._queue.put(event)

    # ── Helpers ────────────────────────────────────────────────────────────────

    def add_symbol(self, symbol: str, keyword: Optional[str] = None) -> bool:
        """
        Dynamically add a symbol to track.
        keyword: custom Google search term (defaults to '{symbol} stock' or from table)
        """
        sym = symbol.upper()
        if sym in self._symbols:
            return False

        kw = keyword or _ALL_KEYWORDS.get(sym) or f"{sym} stock"
        _ALL_KEYWORDS[sym] = kw
        self._symbols.append(sym)
        logger.info(f"TrendsCollector: added {sym} → '{kw}'")
        return True

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def tracked_count(self) -> int:
        return len(self._symbols)
