"""
Stock Collector
───────────────
Ingests US equity price data from:

  1. Alpaca Data API  — free WebSocket streaming for real-time quotes
     Requires ALPACA_API_KEY + ALPACA_SECRET_KEY
     Falls back to REST polling every 60s if WS unavailable.

  2. Alpha Vantage  — supplemental data (reuses VOLTA core key)

Default watchlist: S&P 500 top 100 by market cap.
You can override with FINANCE_CONFIG.stock_watchlist = ["AAPL", "TSLA", ...]
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import ssl
from typing import Optional

import certifi
import requests

from ..models import AssetClass, PriceSnapshot
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.stocks")

# Default top 100 S&P 500 tickers (by approximate market cap, 2025)
_DEFAULT_WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "BRK.B", "LLY",
    "JPM", "V", "UNH", "XOM", "MA", "JNJ", "COST", "HD", "PG", "WMT",
    "NFLX", "BAC", "ABBV", "CRM", "AMD", "ORCL", "CSCO", "MCD", "ACN", "PEP",
    "TMO", "ABT", "IBM", "ADBE", "TXN", "INTC", "PM", "GE", "QCOM", "DHR",
    "INTU", "CAT", "HON", "RTX", "LOW", "SPGI", "UNP", "AMGN", "BKNG", "ISRG",
    "SYK", "GILD", "AXP", "NOW", "TJX", "DE", "REGN", "ADI", "PLD", "VRTX",
    "MU", "BSX", "LRCX", "PANW", "CI", "MMC", "SCHW", "SO", "BDX", "ETN",
    "KLAC", "SLB", "ADP", "EOG", "MO", "APH", "CME", "CB", "AON", "GS",
    "HCA", "WM", "MDLZ", "SNPS", "PH", "NSC", "FCX", "MCK", "FI", "MSI",
    "ITW", "CTAS", "EMR", "WELL", "TGT", "PSX", "CDNS", "DVN", "USB", "F",
]

_ALPACA_REST   = "https://data.alpaca.markets/v2"
_ALPACA_WS     = "wss://stream.data.alpaca.markets/v2/iex"
_POLL_INTERVAL = 60    # seconds between REST polls if WS unavailable


class StockCollector:
    """
    Manages US equity price collection from Alpaca.
    Falls back to Alpha Vantage polling if Alpaca is unavailable.
    """

    def __init__(self, queue: asyncio.Queue):
        self._queue     = queue
        self._watchlist = FINANCE_CONFIG.stock_watchlist or _DEFAULT_WATCHLIST
        self._last_prices: dict[str, float] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ── Public API ────────────────────────────────────────────────────────

    async def start(self) -> None:
        logger.info(f"StockCollector starting — {len(self._watchlist)} tickers")
        self._loop = asyncio.get_running_loop()
        if FINANCE_CONFIG.has_alpaca():
            await asyncio.gather(
                self._alpaca_ws_loop(),
                self._alpaca_snapshot_loop(),
            )
        else:
            logger.warning("No Alpaca key — falling back to Alpha Vantage polling")
            await self._alpha_vantage_loop()

    def watchlist(self) -> list[str]:
        return list(self._watchlist)

    def get_last_price(self, symbol: str) -> Optional[float]:
        return self._last_prices.get(symbol.upper())

    # ── Alpaca WebSocket ───────────────────────────────────────────────────

    async def _alpaca_ws_loop(self) -> None:
        try:
            import websockets
        except ImportError:
            logger.info("websockets not installed — Alpaca WS disabled")
            return

        headers = {
            "APCA-API-KEY-ID":     FINANCE_CONFIG.alpaca_key,
            "APCA-API-SECRET-KEY": FINANCE_CONFIG.alpaca_secret,
        }
        while True:
            try:
                await self._alpaca_ws_connect(websockets, headers)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Alpaca WS error: {exc}. Reconnecting in 15s…")
                await asyncio.sleep(15)

    async def _alpaca_ws_connect(self, websockets, headers: dict) -> None:
        import json
        async with websockets.connect(
            _ALPACA_WS,
            additional_headers=headers,
            ping_interval=30,
            ssl=self._ssl_context(),
        ) as ws:
            # Authenticate
            await ws.send(json.dumps({
                "action": "auth",
                "key":    FINANCE_CONFIG.alpaca_key,
                "secret": FINANCE_CONFIG.alpaca_secret,
            }))
            # Subscribe to trades for all watchlist symbols
            await ws.send(json.dumps({
                "action":  "subscribe",
                "trades":  self._watchlist,
            }))
            logger.info(f"Alpaca WS connected — {len(self._watchlist)} symbols")
            async for raw in ws:
                try:
                    messages = json.loads(raw)
                    for msg in (messages if isinstance(messages, list) else [messages]):
                        if msg.get("T") == "t":  # trade event
                            symbol = msg.get("S", "")
                            price  = float(msg.get("p", 0))
                            if symbol and price > 0:
                                snap = PriceSnapshot(
                                    symbol      = symbol,
                                    asset_class = AssetClass.STOCK,
                                    price       = price,
                                    volume_24h  = float(msg.get("s", 0)),
                                    timestamp   = datetime.datetime.utcnow(),
                                )
                                self._last_prices[symbol] = price
                                await self._queue.put(snap)
                except Exception:
                    pass

    # ── Alpaca snapshot REST (once per minute, richer data) ────────────────

    async def _alpaca_snapshot_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(_POLL_INTERVAL)
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self._fetch_alpaca_snapshots)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Alpaca snapshot error: {exc}")

    def _fetch_alpaca_snapshots(self) -> None:
        """Fetch snapshots (includes prev close, daily OHLCV) for full watchlist."""
        headers = {
            "APCA-API-KEY-ID":     FINANCE_CONFIG.alpaca_key,
            "APCA-API-SECRET-KEY": FINANCE_CONFIG.alpaca_secret,
        }
        # Batch in groups of 100 (Alpaca limit)
        for i in range(0, len(self._watchlist), 100):
            batch = self._watchlist[i:i+100]
            try:
                resp = requests.get(
                    f"{_ALPACA_REST}/stocks/snapshots",
                    headers=headers,
                    params={"symbols": ",".join(batch), "feed": "iex"},
                    timeout=10,
                )
                if resp.status_code != 200:
                    continue
                data = resp.json()
                for symbol, snap_data in data.items():
                    daily = snap_data.get("dailyBar", {})
                    trade = snap_data.get("latestTrade", {})
                    prev  = snap_data.get("prevDailyBar", {})
                    price = trade.get("p") or daily.get("c") or 0.0
                    prev_close = prev.get("c") or price
                    chg_pct = ((price - prev_close) / prev_close * 100) if prev_close else 0.0
                    snap = PriceSnapshot(
                        symbol         = symbol,
                        asset_class    = AssetClass.STOCK,
                        price          = float(price),
                        change_24h_pct = float(chg_pct),
                        volume_24h     = float(daily.get("v", 0)),
                        timestamp      = datetime.datetime.utcnow(),
                    )
                    self._last_prices[symbol] = float(price)
                    # Put synchronously (we're in an executor)
                    if self._loop is None:
                        continue
                    self._loop.call_soon_threadsafe(
                        self._queue.put_nowait, snap
                    )
                logger.debug(f"Alpaca snapshots: refreshed {len(data)} stocks")
            except Exception as exc:
                logger.warning(f"Alpaca snapshot batch error: {exc}")

    @staticmethod
    def _ssl_context() -> ssl.SSLContext:
        return ssl.create_default_context(cafile=certifi.where())

    # ── Alpha Vantage fallback ─────────────────────────────────────────────

    async def _alpha_vantage_loop(self) -> None:
        """Slow fallback — 25 calls/day free tier means only a few symbols."""
        if not FINANCE_CONFIG.alpha_vantage_key:
            logger.warning("No Alpha Vantage key either — stock price collector inactive")
            return
        # Only poll top 10 if on free tier
        priority = self._watchlist[:10]
        while True:
            for symbol in priority:
                try:
                    await asyncio.sleep(15)  # 25 calls/day = 1 per ~3500s, but batch lightly
                    loop = asyncio.get_event_loop()
                    snap = await loop.run_in_executor(None, self._av_quote, symbol)
                    if snap:
                        await self._queue.put(snap)
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    logger.warning(f"Alpha Vantage {symbol}: {exc}")

    def _av_quote(self, symbol: str) -> Optional[PriceSnapshot]:
        url = (
            f"https://www.alphavantage.co/query"
            f"?function=GLOBAL_QUOTE&symbol={symbol}"
            f"&apikey={FINANCE_CONFIG.alpha_vantage_key}"
        )
        try:
            resp  = requests.get(url, timeout=8)
            quote = resp.json().get("Global Quote", {})
            price = float(quote.get("05. price", 0))
            if not price:
                return None
            prev  = float(quote.get("08. previous close", price))
            chg   = ((price - prev) / prev * 100) if prev else 0.0
            snap  = PriceSnapshot(
                symbol         = symbol,
                asset_class    = AssetClass.STOCK,
                price          = price,
                change_24h_pct = chg,
                volume_24h     = float(quote.get("06. volume", 0)),
                timestamp      = datetime.datetime.utcnow(),
            )
            self._last_prices[symbol] = price
            return snap
        except Exception:
            return None
