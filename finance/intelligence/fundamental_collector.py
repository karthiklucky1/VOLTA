"""
Fundamental Data Collector
───────────────────────────
Fetches company health metrics from yfinance (FREE — no API key needed).

WHAT WE COLLECT
────────────────
  Valuation:
    pe_trailing       — Trailing 12-month P/E ratio
    pe_forward        — Forward P/E (analyst estimate)
    price_to_book     — Price / Book value
    price_to_sales    — P/S ratio (good for unprofitable companies)
    ev_to_ebitda      — Enterprise value / EBITDA

  Growth:
    revenue_growth    — YoY revenue growth rate
    earnings_growth   — YoY earnings growth rate
    earnings_surprise — Last quarter surprise vs estimate (%)

  Profitability:
    profit_margin     — Net margin
    operating_margin  — Operating margin
    roe               — Return on equity
    roa               — Return on assets

  Risk:
    debt_to_equity    — Leverage ratio
    short_float       — Short interest as % of float (high = bearish pressure)
    beta              — Sensitivity to market moves

  Analyst consensus:
    analyst_upside    — (target_price / current_price) - 1
    analyst_buy_pct   — % of analysts with BUY/STRONG BUY rating

  Composite:
    fundamental_score — Weighted 0-1 score (1 = very healthy)

WHY FUNDAMENTALS MATTER
────────────────────────
  Price = direction of the trade
  Fundamentals = SIZE of the trade

  A stock with great technicals but P/E of 400 and high short interest is
  very different from one with P/E of 18, growing earnings, and analysts at 85% buy.
  The ML model uses both to determine both DIRECTION and MAGNITUDE of expected move.

CRYPTO NOTE
────────────
  Crypto has no traditional fundamentals. For crypto symbols we return
  only on-chain proxies: market cap rank, volume/market cap ratio (activity),
  and a neutral fundamental_score of 0.5.

CACHING
────────
  Results are in-memory cached for 6 hours per symbol to avoid hammering yfinance.
  Force refresh with: FUND.refresh("AAPL")
"""

from __future__ import annotations

import datetime
import logging
from typing import Optional

logger = logging.getLogger("volta.finance.fundamentals")

# Cache duration in hours
_CACHE_HOURS = 6

# Crypto symbols — no traditional fundamentals available
_CRYPTO_SYMS = {
    "BTC","ETH","SOL","BNB","XRP","ADA","DOGE","AVAX","DOT",
    "MATIC","LINK","UNI","ATOM","LTC","BCH","TON","SHIB","PEPE","TRX","XLM",
}

# Healthy thresholds used in fundamental_score calculation
_GOOD_PE_RANGE = (8.0, 35.0)     # P/E between 8 and 35 = reasonable valuation
_GOOD_GROWTH   = 0.10             # 10%+ revenue growth = healthy
_GOOD_MARGIN   = 0.12             # 12%+ net margin = profitable


class FundamentalCollector:
    """
    Fetches and caches fundamental metrics for stocks and crypto.
    Call FUND.get("AAPL") to retrieve a feature dict for the ML model.
    """

    def __init__(self):
        self._cache: dict[str, dict] = {}          # symbol → data dict
        self._cache_ts: dict[str, datetime.datetime] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def get(self, symbol: str) -> dict:
        """
        Returns a fundamental feature dict for the symbol.
        Always returns a dict (never raises) — missing values default to 0.
        """
        sym = symbol.upper()

        # Crypto: return proxy metrics
        if sym in _CRYPTO_SYMS:
            return self._crypto_proxy(sym)

        # Check in-memory cache
        cached = self._from_cache(sym)
        if cached is not None:
            return cached

        # Fetch fresh
        data = self._fetch_stock(sym)
        self._cache[sym] = data
        self._cache_ts[sym] = datetime.datetime.utcnow()
        return data

    def refresh(self, symbol: str) -> dict:
        """Force-refresh and return updated fundamentals."""
        sym = symbol.upper()
        if sym in self._cache:
            del self._cache[sym]
        return self.get(sym)

    def fundamental_score(self, data: dict) -> float:
        """
        Compute a single 0-1 composite health score from a fundamental dict.
        1.0 = outstanding fundamentals, 0.0 = distressed / very risky.
        """
        score = 0.0
        weight_total = 0.0

        def add(value, weight, good_fn):
            nonlocal score, weight_total
            if value != 0.0:
                score += weight * good_fn(value)
                weight_total += weight

        # P/E in healthy range
        pe = data.get("pe_trailing", 0.0) or 0.0
        add(pe, 0.20, lambda v: 1.0 if _GOOD_PE_RANGE[0] <= v <= _GOOD_PE_RANGE[1] else
                                0.5 if v < _GOOD_PE_RANGE[0] * 2 else 0.0)

        # Revenue growth
        rg = data.get("revenue_growth", 0.0) or 0.0
        add(rg, 0.20, lambda v: min(1.0, v / _GOOD_GROWTH) if v > 0 else 0.0)

        # Net margin
        pm = data.get("profit_margin", 0.0) or 0.0
        add(pm, 0.15, lambda v: min(1.0, v / _GOOD_MARGIN) if v > 0 else 0.0)

        # Analyst upside
        au = data.get("analyst_upside", 0.0) or 0.0
        add(au, 0.15, lambda v: min(1.0, (v + 0.5) / 1.0) if v > -0.5 else 0.0)

        # Low short interest (high short = bearish pressure)
        sf = data.get("short_float", 0.0) or 0.0
        add(sf, 0.10, lambda v: 1.0 - min(1.0, v / 0.30))  # 30% short = score 0

        # Low debt-to-equity
        de = data.get("debt_to_equity", 0.0) or 0.0
        add(de, 0.10, lambda v: 1.0 - min(1.0, v / 200.0))  # 200% D/E = score 0

        # Beta: near 1.0 is "market neutral" — extreme beta = risky
        beta = data.get("beta", 1.0) or 1.0
        add(beta, 0.10, lambda v: 1.0 - min(1.0, abs(v - 1.0) / 2.0))

        if weight_total == 0:
            return 0.5  # unknown

        raw = score / weight_total
        return round(max(0.0, min(1.0, raw)), 4)

    # ── Stock fetcher ──────────────────────────────────────────────────────────

    def _fetch_stock(self, symbol: str) -> dict:
        """Fetch fundamental data from yfinance for a stock symbol."""
        try:
            import yfinance as yf
        except ImportError:
            logger.warning("yfinance not installed — fundamentals unavailable")
            return self._empty()

        try:
            ticker = yf.Ticker(symbol)
            info   = ticker.info or {}

            # ── Extract raw metrics ────────────────────────────────────────
            pe_t = self._safe(info, "trailingPE")
            pe_f = self._safe(info, "forwardPE")
            ptb  = self._safe(info, "priceToBook")
            pts  = self._safe(info, "priceToSalesTrailing12Months")
            ev_e = self._safe(info, "enterpriseToEbitda")

            rg   = self._safe(info, "revenueGrowth")
            eg   = self._safe(info, "earningsGrowth")
            pm   = self._safe(info, "profitMargins")
            om   = self._safe(info, "operatingMargins")
            roe  = self._safe(info, "returnOnEquity")
            roa  = self._safe(info, "returnOnAssets")

            de   = self._safe(info, "debtToEquity")
            sf   = self._safe(info, "shortPercentOfFloat")
            beta = self._safe(info, "beta")

            # Analyst consensus
            target = self._safe(info, "targetMeanPrice")
            curr   = self._safe(info, "currentPrice") or self._safe(info, "regularMarketPrice")
            upside = ((target / curr) - 1.0) if (target and curr and curr > 0) else 0.0

            n_analysts = self._safe(info, "numberOfAnalystOpinions") or 0
            rec = (info.get("recommendationKey") or "").lower()
            buy_pct = 0.70 if rec in ("buy","strong_buy") else \
                      0.50 if rec == "hold" else \
                      0.20 if rec in ("sell","underperform") else 0.50

            # Earnings surprise from last quarter (if available)
            surprise = 0.0
            try:
                earnings_df = ticker.earnings_history
                if earnings_df is not None and not earnings_df.empty:
                    last = earnings_df.iloc[-1]
                    est  = float(last.get("epsEstimate", 0) or 0)
                    act  = float(last.get("epsActual",   0) or 0)
                    if est != 0:
                        surprise = (act - est) / abs(est)
            except Exception:
                pass

            data = {
                # Valuation
                "pe_trailing":      pe_t,
                "pe_forward":       pe_f,
                "price_to_book":    ptb,
                "price_to_sales":   pts,
                "ev_to_ebitda":     ev_e,
                # Growth
                "revenue_growth":   rg,
                "earnings_growth":  eg,
                "earnings_surprise":surprise,
                # Profitability
                "profit_margin":    pm,
                "operating_margin": om,
                "roe":              roe,
                "roa":              roa,
                # Risk
                "debt_to_equity":   de,
                "short_float":      sf,
                "beta":             beta,
                # Analyst
                "analyst_upside":   round(upside, 4),
                "analyst_buy_pct":  buy_pct,
                "n_analysts":       n_analysts,
                "recommendation":   rec,
                # Meta
                "sector":           info.get("sector", ""),
                "market_cap":       self._safe(info, "marketCap"),
            }

            # Compute composite score
            data["fundamental_score"] = self.fundamental_score(data)

            logger.debug(
                f"Fundamentals {symbol}: PE={pe_t:.1f} growth={rg:.1%} "
                f"upside={upside:.1%} score={data['fundamental_score']:.2f}"
                if all(v is not None for v in [pe_t, rg]) else
                f"Fundamentals {symbol}: partial data, score={data.get('fundamental_score', 0):.2f}"
            )
            return data

        except Exception as exc:
            logger.warning(f"Fundamental fetch failed for {symbol}: {exc}")
            return self._empty()

    # ── Crypto proxy ──────────────────────────────────────────────────────────

    def _crypto_proxy(self, symbol: str) -> dict:
        """
        For crypto: return proxy metrics from yfinance coin data.
        No traditional P/E — instead use volume/market cap ratio as activity.
        """
        try:
            import yfinance as yf
            crypto_map = {
                "BTC":"BTC-USD","ETH":"ETH-USD","SOL":"SOL-USD","BNB":"BNB-USD",
                "XRP":"XRP-USD","ADA":"ADA-USD","DOGE":"DOGE-USD","AVAX":"AVAX-USD",
            }
            ticker_sym = crypto_map.get(symbol, f"{symbol}-USD")
            info = yf.Ticker(ticker_sym).info or {}

            mc    = self._safe(info, "marketCap") or 0
            vol   = self._safe(info, "volume24Hr") or self._safe(info, "volume") or 0
            ratio = min(vol / mc, 0.5) if mc > 0 else 0.0   # activity ratio (higher = more liquid)

        except Exception:
            ratio = 0.0

        return {
            "pe_trailing":        0.0,
            "pe_forward":         0.0,
            "price_to_book":      0.0,
            "price_to_sales":     0.0,
            "ev_to_ebitda":       0.0,
            "revenue_growth":     0.0,
            "earnings_growth":    0.0,
            "earnings_surprise":  0.0,
            "profit_margin":      0.0,
            "operating_margin":   0.0,
            "roe":                0.0,
            "roa":                0.0,
            "debt_to_equity":     0.0,
            "short_float":        0.0,
            "beta":               1.5,   # crypto is historically more volatile
            "analyst_upside":     0.0,
            "analyst_buy_pct":    0.5,
            "n_analysts":         0,
            "recommendation":     "",
            "sector":             "crypto",
            "market_cap":         0.0,
            "volume_activity":    ratio,
            "fundamental_score":  0.5,   # neutral — no fundamentals for crypto
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _from_cache(self, symbol: str) -> Optional[dict]:
        if symbol not in self._cache:
            return None
        age = (datetime.datetime.utcnow() - self._cache_ts[symbol]).total_seconds() / 3600
        if age > _CACHE_HOURS:
            return None
        return self._cache[symbol]

    @staticmethod
    def _safe(d: dict, key: str) -> Optional[float]:
        """Safely extract a numeric value from yfinance info dict."""
        val = d.get(key)
        if val is None:
            return 0.0
        try:
            f = float(val)
            return f if -1e9 < f < 1e12 else 0.0  # sanity bounds
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _empty() -> dict:
        return {
            "pe_trailing": 0.0, "pe_forward": 0.0, "price_to_book": 0.0,
            "price_to_sales": 0.0, "ev_to_ebitda": 0.0, "revenue_growth": 0.0,
            "earnings_growth": 0.0, "earnings_surprise": 0.0, "profit_margin": 0.0,
            "operating_margin": 0.0, "roe": 0.0, "roa": 0.0, "debt_to_equity": 0.0,
            "short_float": 0.0, "beta": 1.0, "analyst_upside": 0.0,
            "analyst_buy_pct": 0.5, "n_analysts": 0, "recommendation": "",
            "sector": "", "market_cap": 0.0, "fundamental_score": 0.5,
        }


# ── Singleton ─────────────────────────────────────────────────────────────────
FUND = FundamentalCollector()
