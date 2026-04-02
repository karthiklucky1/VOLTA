"""
Price History Store
────────────────────
SQLite-backed OHLCV (Open/High/Low/Close/Volume) store.

Fetches historical data from yfinance (free, no API key) and caches it locally
so the ML model and technical analysis engine always have a full data window.

WHAT IS STORED
──────────────
  - Daily OHLCV bars for up to 2 years
  - Refreshed once per day for stocks, once per 4 hours for crypto
  - Stored per symbol in a single SQLite table

WHY yfinance
────────────
  - 100% free, no key, no rate-limit issues for daily bars
  - Works for both stocks (NYSE/NASDAQ) and crypto (BTC-USD, ETH-USD)
  - 2 years of daily history = ~500 rows per symbol = enough for XGBoost training
"""

from __future__ import annotations

import datetime
import logging
import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd

from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.price_history")

_STALE_STOCK_HOURS  = 24   # refresh stocks once per day
_STALE_CRYPTO_HOURS = 4    # refresh crypto every 4 hours


class PriceHistoryStore:
    """
    Provides OHLCV history DataFrames for any symbol.
    Usage:
        df = PRICE_HISTORY.get("AAPL", days=252)
        df = PRICE_HISTORY.get("BTC-USD", days=365)
    """

    def __init__(self, db_path: Optional[str] = None):
        self._db_path = db_path or str(
            Path(FINANCE_CONFIG.db_path).parent / "ohlcv_history.db"
        )
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ── Public API ────────────────────────────────────────────────────────────

    def get(self, symbol: str, days: int = 252) -> Optional[pd.DataFrame]:
        """
        Returns a DataFrame with columns: date, open, high, low, close, volume.
        Fetches/refreshes from yfinance if the local cache is stale.
        Returns None if data is unavailable.
        """
        ticker = self._to_yf_ticker(symbol)
        self._refresh_if_stale(symbol, ticker)
        return self._load(symbol, days)

    def get_cached(self, symbol: str, days: int = 252) -> Optional[pd.DataFrame]:
        """
        Load only the locally cached history.
        This avoids network access inside latency-sensitive prediction paths.
        """
        return self._load(symbol, days)

    def refresh(self, symbol: str) -> bool:
        """Force-refresh a symbol's history from yfinance. Returns True on success."""
        ticker = self._to_yf_ticker(symbol)
        return self._fetch_and_store(symbol, ticker)

    def latest_close(self, symbol: str) -> Optional[float]:
        """Quick access to the most recent close price."""
        df = self.get(symbol, days=5)
        if df is None or df.empty:
            return None
        return float(df["close"].iloc[-1])

    # ── Internal ──────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ohlcv (
                    symbol  TEXT    NOT NULL,
                    date    TEXT    NOT NULL,
                    open    REAL,
                    high    REAL,
                    low     REAL,
                    close   REAL    NOT NULL,
                    volume  REAL,
                    PRIMARY KEY (symbol, date)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS refresh_log (
                    symbol      TEXT PRIMARY KEY,
                    last_fetch  TEXT NOT NULL
                )
            """)
            conn.commit()

    def _refresh_if_stale(self, symbol: str, ticker: str) -> None:
        stale_hours = _STALE_CRYPTO_HOURS if self._is_crypto(symbol) else _STALE_STOCK_HOURS
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT last_fetch FROM refresh_log WHERE symbol = ?", (symbol,)
            ).fetchone()

        if row:
            last = datetime.datetime.fromisoformat(row[0])
            age_hours = (datetime.datetime.utcnow() - last).total_seconds() / 3600
            if age_hours < stale_hours:
                return   # Cache is fresh

        self._fetch_and_store(symbol, ticker)

    def _fetch_and_store(self, symbol: str, ticker: str) -> bool:
        """Fetch 2 years of daily OHLCV from yfinance and upsert into SQLite."""
        try:
            import yfinance as yf
        except ImportError:
            logger.warning("yfinance not installed — pip install yfinance")
            return False

        try:
            logger.debug(f"Fetching OHLCV history for {symbol} ({ticker})…")
            tf = yf.Ticker(ticker)
            df = tf.history(period="2y", interval="1d", auto_adjust=True)

            if df.empty:
                logger.warning(f"yfinance returned empty DataFrame for {ticker}")
                return False

            df = df.reset_index()
            df.columns = [c.lower() for c in df.columns]

            # Normalise date column (can be 'date' or 'datetime')
            if "datetime" in df.columns:
                df = df.rename(columns={"datetime": "date"})
            df["date"]   = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["symbol"] = symbol

            # Keep only what we need
            keep = ["symbol", "date", "open", "high", "low", "close", "volume"]
            df = df[[c for c in keep if c in df.columns]]
            df = df.dropna(subset=["close"])

            rows = df.to_records(index=False).tolist()
            placeholders = ",".join(["?" for _ in keep])
            with sqlite3.connect(self._db_path) as conn:
                conn.executemany(
                    f"INSERT OR REPLACE INTO ohlcv({','.join(keep)}) VALUES ({placeholders})",
                    rows,
                )
                conn.execute(
                    "INSERT OR REPLACE INTO refresh_log(symbol, last_fetch) VALUES (?,?)",
                    (symbol, datetime.datetime.utcnow().isoformat()),
                )
                conn.commit()

            logger.debug(f"Stored {len(df)} OHLCV bars for {symbol}")
            return True

        except Exception as exc:
            logger.warning(f"yfinance fetch failed for {ticker}: {exc}")
            return False

    def _load(self, symbol: str, days: int) -> Optional[pd.DataFrame]:
        try:
            cutoff = (
                datetime.datetime.utcnow() - datetime.timedelta(days=days)
            ).strftime("%Y-%m-%d")
            with sqlite3.connect(self._db_path) as conn:
                df = pd.read_sql(
                    "SELECT date, open, high, low, close, volume "
                    "FROM ohlcv WHERE symbol=? AND date>=? ORDER BY date",
                    conn, params=(symbol, cutoff)
                )
            if df.empty:
                return None
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()
            return df
        except Exception as exc:
            logger.warning(f"OHLCV load failed for {symbol}: {exc}")
            return None

    @staticmethod
    def _to_yf_ticker(symbol: str) -> str:
        """Convert our internal symbol to yfinance ticker."""
        # Common crypto mappings (yfinance uses BTC-USD format)
        crypto_map = {
            "BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD",
            "BNB": "BNB-USD", "XRP": "XRP-USD", "ADA": "ADA-USD",
            "DOGE": "DOGE-USD", "AVAX": "AVAX-USD", "DOT": "DOT-USD",
            "MATIC": "MATIC-USD", "LINK": "LINK-USD", "UNI": "UNI-USD",
            "ATOM": "ATOM-USD", "LTC": "LTC-USD", "BCH": "BCH-USD",
            "TON": "TON-USD", "SHIB": "SHIB-USD",
        }
        return crypto_map.get(symbol.upper(), symbol.upper())

    @staticmethod
    def _is_crypto(symbol: str) -> bool:
        crypto = {"BTC","ETH","SOL","BNB","XRP","ADA","DOGE","AVAX","DOT",
                  "MATIC","LINK","UNI","ATOM","LTC","BCH","TON","SHIB"}
        return symbol.upper() in crypto


# ── Singleton ─────────────────────────────────────────────────────────────────
PRICE_HISTORY = PriceHistoryStore()
