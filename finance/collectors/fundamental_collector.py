"""
Fundamental Collector
─────────────────────
Fetches company/asset fundamentals using yfinance (FREE, no API key needed).

FOR STOCKS
──────────
  - P/E ratio (trailing & forward)
  - Revenue growth (YoY %)
  - Earnings surprise (actual vs estimate %)
  - Analyst price target (upside/downside %)
  - Short float % (bearish pressure indicator)
  - Institutional ownership %
  - Debt-to-equity ratio
  - Profit margins

FOR CRYPTO
──────────
  - 24h volume / market cap ratio  (high = active market)
  - Market dominance (BTC.D proxy)
  - Circulating supply vs max supply (scarcity)

WHY THIS MATTERS
────────────────
  A stock can have great price momentum but terrible fundamentals →
  high probability of reversal. The ML model uses this as a "reality check"
  against pure price-action signals.

OUTPUT FORMAT
─────────────
  {
    "symbol": "AAPL",
    "pe_trailing": 28.5,
    "pe_forward": 24.1,
    "revenue_growth": 0.08,       ← 8% YoY growth
    "earnings_surprise": 0.05,    ← beat by 5%
    "analyst_upside": 0.12,       ← analyst target 12% above current
    "short_float": 0.008,         ← 0.8% short interest
    "debt_to_equity": 1.8,
    "profit_margin": 0.25,
    "institutional_pct": 0.61,
    "fundamental_score": 0.72,    ← 0-1 composite score
    "fetched_at": "2026-03-31T...",
  }
"""

from __future__ import annotations

import asyncio
import datetime
import logging
from typing import Optional

logger = logging.getLogger("volta.finance.fundamentals")

# Refresh interval — fundamentals are slow-changing
_REFRESH_INTERVAL_SECS = 3600 * 6   # every 6 hours

# Stocks that are also in our watchlist
_DEFAULT_STOCKS = [
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "AMD",
    "NFLX", "COIN", "MSTR", "JPM", "BAC", "GS", "SPY", "QQQ",
]

# Crypto we track (yfinance IDs)
_CRYPTO_TICKERS = {
    "BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD",
    "BNB": "BNB-USD", "XRP": "XRP-USD",
}


class FundamentalCollector:
    """
    Periodically fetches and caches fundamental data for tracked assets.
    Cache is held in memory (fundamentals don't need persistent storage).

    Usage:
        fc = FundamentalCollector(symbols=["AAPL","TSLA","BTC"])
        await fc.start()                   # background refresh loop

        data = fc.get("AAPL")             # immediate cache lookup
        score = fc.get_score("AAPL")      # 0-1 composite score
    """

    def __init__(self, symbols: Optional[list[str]] = None):
        self._symbols: list[str] = symbols or _DEFAULT_STOCKS
        self._cache: dict[str, dict] = {}
        self._enabled = False

    # ── Public API ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        try:
            import yfinance  # noqa
            self._enabled = True
        except ImportError:
            logger.warning("yfinance not installed — fundamental collector disabled. "
                           "Install: pip install yfinance")
            return

        logger.info(f"FundamentalCollector starting — {len(self._symbols)} symbols")
        # Initial load
        await self._refresh_all()
        # Background refresh loop
        while True:
            try:
                await asyncio.sleep(_REFRESH_INTERVAL_SECS)
                await self._refresh_all()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Fundamental refresh error: {exc}")
                await asyncio.sleep(300)

    def get(self, symbol: str) -> Optional[dict]:
        """Return cached fundamentals dict, or None if not yet fetched."""
        return self._cache.get(symbol.upper())

    def get_score(self, symbol: str) -> Optional[float]:
        """Return the pre-computed composite fundamental_score (0–1)."""
        data = self.get(symbol)
        return data.get("fundamental_score") if data else None

    def add_symbol(self, symbol: str) -> None:
        sym = symbol.upper()
        if sym not in self._symbols:
            self._symbols.append(sym)

    # ── Refresh loop ──────────────────────────────────────────────────────────

    async def _refresh_all(self) -> None:
        loop = asyncio.get_event_loop()
        for sym in self._symbols:
            try:
                data = await loop.run_in_executor(None, self._fetch, sym)
                if data:
                    self._cache[sym] = data
            except Exception as exc:
                logger.warning(f"Fundamental fetch failed for {sym}: {exc}")
            await asyncio.sleep(0.5)   # gentle pacing

    def _fetch(self, symbol: str) -> Optional[dict]:
        import yfinance as yf

        ticker_str = _CRYPTO_TICKERS.get(symbol.upper(), symbol.upper())
        is_crypto   = symbol.upper() in _CRYPTO_TICKERS

        try:
            tk = yf.Ticker(ticker_str)
            info = tk.info or {}
        except Exception as exc:
            logger.debug(f"yfinance info failed for {ticker_str}: {exc}")
            return None

        if is_crypto:
            return self._parse_crypto(symbol, info)
        else:
            return self._parse_stock(symbol, info)

    # ── Stock parsing ─────────────────────────────────────────────────────────

    def _parse_stock(self, symbol: str, info: dict) -> dict:
        current_price   = info.get("currentPrice") or info.get("regularMarketPrice") or 0
        target_price    = info.get("targetMeanPrice") or 0
        analyst_upside  = ((target_price - current_price) / current_price
                           if current_price > 0 else 0.0)

        pe_trailing     = info.get("trailingPE")      or 0.0
        pe_forward      = info.get("forwardPE")       or 0.0
        revenue_growth  = info.get("revenueGrowth")   or 0.0   # e.g. 0.08 = 8%
        earnings_growth = info.get("earningsGrowth")  or 0.0
        short_float     = info.get("shortPercentOfFloat") or 0.0
        debt_equity     = info.get("debtToEquity")    or 0.0
        profit_margin   = info.get("profitMargins")   or 0.0
        inst_pct        = info.get("institutionPercentHeld") or 0.0

        # Earnings surprise from latest earnings
        earnings_surprise = 0.0
        try:
            # yfinance sometimes has quarterly earnings
            earnings = yf.Ticker(symbol).earnings_dates
            if earnings is not None and not earnings.empty:
                latest = earnings.iloc[0]
                actual   = latest.get("Reported EPS", 0) or 0
                estimate = latest.get("EPS Estimate", 0) or 1
                if estimate != 0:
                    earnings_surprise = (actual - estimate) / abs(estimate)
        except Exception:
            pass

        # Composite score (higher = better fundamentals)
        score = self._stock_score(
            pe_trailing, pe_forward, revenue_growth, earnings_growth,
            analyst_upside, short_float, debt_equity, profit_margin
        )

        return {
            "symbol":           symbol,
            "asset_type":       "stock",
            "current_price":    current_price,
            "pe_trailing":      pe_trailing,
            "pe_forward":       pe_forward,
            "revenue_growth":   revenue_growth,
            "earnings_growth":  earnings_growth,
            "earnings_surprise":earnings_surprise,
            "analyst_upside":   round(analyst_upside, 4),
            "short_float":      short_float,
            "debt_to_equity":   debt_equity,
            "profit_margin":    profit_margin,
            "institutional_pct":inst_pct,
            "market_cap":       info.get("marketCap") or 0,
            "fundamental_score":round(score, 4),
            "fetched_at":       datetime.datetime.utcnow().isoformat(),
        }

    def _parse_crypto(self, symbol: str, info: dict) -> dict:
        price      = info.get("regularMarketPrice") or info.get("previousClose") or 0
        market_cap = info.get("marketCap") or 0
        volume_24h = info.get("volume24Hr") or info.get("regularMarketVolume") or 0

        # Volume/MarketCap ratio — high = active interest
        vol_to_mcap = (volume_24h / market_cap) if market_cap > 0 else 0.0

        # Circulating vs max supply (scarcity score)
        circulating = info.get("circulatingSupply") or 0
        max_supply  = info.get("maxSupply") or circulating or 1
        scarcity    = 1.0 - (circulating / max_supply) if max_supply > 0 else 0.5

        # Simple crypto score: activity + scarcity
        score = min(1.0, vol_to_mcap * 50) * 0.6 + scarcity * 0.4

        return {
            "symbol":            symbol,
            "asset_type":        "crypto",
            "current_price":     price,
            "market_cap":        market_cap,
            "volume_24h":        volume_24h,
            "vol_to_mcap_ratio": round(vol_to_mcap, 6),
            "circulating_supply":circulating,
            "max_supply":        max_supply,
            "scarcity_score":    round(scarcity, 4),
            "fundamental_score": round(score, 4),
            "fetched_at":        datetime.datetime.utcnow().isoformat(),
        }

    @staticmethod
    def _stock_score(pe_t, pe_f, rev_growth, earn_growth,
                     analyst_upside, short_float, debt_eq, profit_margin) -> float:
        """
        Composite fundamental quality score from 0 (very poor) to 1 (excellent).

        Scoring breakdown (each component 0-1, then weighted):
          30% Growth   — revenue + earnings growth
          25% Valuation — P/E vs reasonable range (15-30 = good)
          20% Analyst   — analyst consensus upside
          15% Margin    — profit margin
          10% Risk      — short interest & leverage penalty
        """
        # Growth score
        avg_growth  = (rev_growth + earn_growth) / 2
        growth_sc   = min(1.0, max(0.0, avg_growth * 5))   # 20% growth → 1.0

        # Valuation score (sweet spot: P/E 15-30)
        pe = pe_f if pe_f > 0 else pe_t
        if pe <= 0:
            val_sc = 0.5    # Unknown valuation → neutral
        elif pe < 10:
            val_sc = 0.4    # Possibly value trap
        elif pe <= 25:
            val_sc = 1.0    # Excellent value
        elif pe <= 40:
            val_sc = 0.7    # Slightly rich but ok for growth
        elif pe <= 60:
            val_sc = 0.4    # Expensive
        else:
            val_sc = 0.1    # Very expensive

        # Analyst score
        analyst_sc  = min(1.0, max(0.0, (analyst_upside + 0.20) / 0.40))

        # Margin score
        margin_sc   = min(1.0, max(0.0, profit_margin * 4))  # 25% margin → 1.0

        # Risk penalty
        short_pen   = max(0.0, 1.0 - short_float * 5)       # 20% short = 0
        leverage_pen= max(0.0, 1.0 - debt_eq / 500)         # D/E > 500 = 0
        risk_sc     = (short_pen + leverage_pen) / 2

        return (
            growth_sc   * 0.30 +
            val_sc      * 0.25 +
            analyst_sc  * 0.20 +
            margin_sc   * 0.15 +
            risk_sc     * 0.10
        )

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def cache_size(self) -> int:
        return len(self._cache)


# ── Singleton ─────────────────────────────────────────────────────────────────
FUNDAMENTAL_COLLECTOR = FundamentalCollector()
