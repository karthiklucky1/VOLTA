"""
Crypto Collector
────────────────
Ingests crypto price data from two sources:

  1. CoinGecko REST API  — top N coins by market cap, prices, 24h change
     ✅ FREE tier — no API key needed for public endpoints.
        Rate limit: ~10–30 calls/min on free tier.
        Automatically adds x-cg-demo-api-key header if COINGECKO_API_KEY is set
        in .env (optional — for higher rate limits on Demo plan).

  2. Binance Public WebSocket  — real-time price ticks (no API key needed)
     Streams 24hr mini-ticker for each tracked coin.

Also exposes:
  - get_simple_price(symbols)  — one-shot free-tier price fetch
  - get_price_signal(symbol)   — market signal dict (price, change, volume)

Outputs PriceSnapshot objects to an async queue for downstream consumers.
"""

from __future__ import annotations

import asyncio
import json
import datetime
import logging
import ssl
from typing import AsyncIterator, Optional

import certifi
import requests

from ..models import AssetClass, PriceSnapshot
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.crypto")

# CoinGecko base URL
_COINGECKO_BASE = "https://api.coingecko.com/api/v3"
# Seconds between full CoinGecko refreshes (respect free tier rate limits)
_COINGECKO_INTERVAL = 60

# CoinCap WebSocket — free, no key, not geo-blocked (fallback for Binance)
_COINCAP_WS = "wss://ws.coincap.io/prices"
# CoinCap asset ID → our symbol
_COINCAP_ID_TO_SYM: dict[str, str] = {
    "bitcoin": "BTC", "ethereum": "ETH", "solana": "SOL",
    "binance-coin": "BNB", "ripple": "XRP", "cardano": "ADA",
    "avalanche": "AVAX", "polkadot": "DOT", "chainlink": "LINK",
    "dogecoin": "DOGE", "shiba-inu": "SHIB", "matic-network": "MATIC",
    "tron": "TRX", "litecoin": "LTC", "uniswap": "UNI",
    "pepe": "PEPE", "toncoin": "TON", "bitcoin-cash": "BCH",
    "stellar": "XLM", "monero": "XMR",
}
_SYM_TO_COINCAP_ID: dict[str, str] = {v: k for k, v in _COINCAP_ID_TO_SYM.items()}


class CryptoCollector:
    """
    Manages crypto price collection from CoinGecko + Binance WebSocket.
    Call `start()` to begin — it runs forever until cancelled.
    """

    def __init__(self, queue: asyncio.Queue, top_n: int = 50):
        self._queue = queue
        self._top_n = top_n
        self._tracked_symbols: list[str] = []   # e.g. ["BTC", "ETH", ...]
        self._coin_id_map: dict[str, str] = {}   # symbol → coingecko id
        self._last_prices: dict[str, float] = {}

    # ── Public API ────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Run collectors forever — CoinGecko refresh + Binance WS + CoinCap WS."""
        logger.info("CryptoCollector starting…")
        # Initial load to populate coin list
        await self._refresh_coingecko()
        # Run all loops concurrently; CoinCap is fallback when Binance is geo-blocked
        await asyncio.gather(
            self._coingecko_loop(),
            self._binance_ws_loop(),
            self._coincap_ws_loop(),
        )

    async def get_top_coins(self, n: int = 50) -> list[dict]:
        """One-shot fetch of top N coins — used by other modules."""
        return self._fetch_top_coins(n)

    # ── CoinGecko loop ─────────────────────────────────────────────────────

    async def _coingecko_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(_COINGECKO_INTERVAL)
                await self._refresh_coingecko()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"CoinGecko loop error: {exc}")
                await asyncio.sleep(30)

    async def _refresh_coingecko(self) -> None:
        loop = asyncio.get_event_loop()
        coins = await loop.run_in_executor(None, self._fetch_top_coins, self._top_n)
        for coin in coins:
            snap = PriceSnapshot(
                symbol         = coin["symbol"].upper(),
                asset_class    = AssetClass.CRYPTO,
                price          = coin.get("current_price", 0.0) or 0.0,
                change_1h_pct  = coin.get("price_change_percentage_1h_in_currency", 0.0) or 0.0,
                change_24h_pct = coin.get("price_change_percentage_24h", 0.0) or 0.0,
                volume_24h     = coin.get("total_volume", 0.0) or 0.0,
                market_cap     = coin.get("market_cap", 0.0) or 0.0,
                timestamp      = datetime.datetime.utcnow(),
            )
            self._last_prices[snap.symbol] = snap.price
            self._coin_id_map[snap.symbol] = coin["id"]
            await self._queue.put(snap)
        logger.debug(f"CoinGecko: refreshed {len(coins)} coins")

    def _fetch_top_coins(self, n: int) -> list[dict]:
        """
        Fetch top N coins from CoinGecko /coins/markets endpoint.
        FREE tier — no key required. Key is optional (raises rate limit).
        Retries once with backoff on rate-limit (429) response.
        """
        headers = {}
        if FINANCE_CONFIG.coingecko_key:
            headers["x-cg-demo-api-key"] = FINANCE_CONFIG.coingecko_key

        params = {
            "vs_currency": "usd",
            "order": "market_cap_desc",
            "per_page": min(n, 250),
            "page": 1,
            "sparkline": "false",
            "price_change_percentage": "1h,24h",
        }

        for attempt in range(2):
            try:
                resp = requests.get(
                    f"{_COINGECKO_BASE}/coins/markets",
                    params=params,
                    headers=headers,
                    timeout=12,
                )
                if resp.status_code == 429:
                    # Rate limited — wait and retry once
                    logger.warning("CoinGecko rate limited (429) — retrying in 30s")
                    import time; time.sleep(30)
                    continue
                resp.raise_for_status()
                coins = resp.json()
                self._tracked_symbols = [c["symbol"].upper() for c in coins]
                return coins
            except Exception as exc:
                logger.warning(f"CoinGecko fetch attempt {attempt+1} failed: {exc}")
                if attempt == 0:
                    import time; time.sleep(5)

        return []

    def get_simple_price(self, symbols: list[str]) -> dict[str, dict]:
        """
        One-shot FREE tier price fetch using /simple/price endpoint.
        No API key needed. Returns {symbol: {usd, usd_24h_change, usd_24h_vol}}.

        Example:
            data = collector.get_simple_price(["BTC", "ETH"])
            # {"BTC": {"usd": 65000, "usd_24h_change": 2.3, "usd_24h_vol": 28e9}, ...}
        """
        # Map our symbols to CoinGecko IDs
        id_to_sym: dict[str, str] = {}
        for sym in symbols:
            cg_id = self._coin_id_map.get(sym.upper())
            if cg_id:
                id_to_sym[cg_id] = sym.upper()

        if not id_to_sym:
            # Fallback: use lowercase symbol as ID (works for BTC, ETH, etc.)
            id_to_sym = {s.lower(): s.upper() for s in symbols}

        headers = {}
        if FINANCE_CONFIG.coingecko_key:
            headers["x-cg-demo-api-key"] = FINANCE_CONFIG.coingecko_key

        try:
            resp = requests.get(
                f"{_COINGECKO_BASE}/simple/price",
                params={
                    "ids": ",".join(id_to_sym.keys()),
                    "vs_currencies": "usd",
                    "include_24hr_vol": "true",
                    "include_24hr_change": "true",
                    "include_market_cap": "true",
                },
                headers=headers,
                timeout=10,
            )
            resp.raise_for_status()
            raw = resp.json()

            result: dict[str, dict] = {}
            for cg_id, data in raw.items():
                sym = id_to_sym.get(cg_id, cg_id.upper())
                result[sym] = {
                    "price":      data.get("usd", 0.0),
                    "change_24h": data.get("usd_24h_change", 0.0),
                    "volume_24h": data.get("usd_24h_vol", 0.0),
                    "market_cap": data.get("usd_market_cap", 0.0),
                }
            return result

        except Exception as exc:
            logger.warning(f"CoinGecko simple/price failed: {exc}")
            return {}

    def get_price_signal(self, symbol: str) -> Optional[dict]:
        """
        Returns a market signal dict for a single symbol.
        Combines price level + 24h change into a directional score.

          signal > 0  → upward price momentum
          signal < 0  → downward price momentum

        Uses last known price from collector cache first,
        falls back to simple/price API call.
        """
        sym = symbol.upper()
        last = self._last_prices.get(sym)
        if last is None:
            data = self.get_simple_price([sym])
            if sym not in data:
                return None
            price_data = data[sym]
        else:
            price_data = {
                "price":      last,
                "change_24h": 0.0,
                "volume_24h": 0.0,
                "market_cap": 0.0,
            }

        change = price_data["change_24h"]
        # Normalize 24h change to -1..+1 signal
        # ±10% move = ±1.0 signal (saturates beyond 10%)
        market_signal = max(-1.0, min(1.0, change / 10.0))

        return {
            "symbol":        sym,
            "price":         price_data["price"],
            "change_24h_pct": change,
            "volume_24h":    price_data["volume_24h"],
            "market_cap":    price_data["market_cap"],
            "market_signal": round(market_signal, 4),
        }

    # ── Binance WebSocket loop ─────────────────────────────────────────────

    async def _binance_ws_loop(self) -> None:
        """
        Subscribe to Binance mini-ticker stream for all tracked USDT pairs.
        No API key needed — public endpoint.
        Falls back gracefully if websockets package not installed.
        """
        try:
            import websockets
        except ImportError:
            logger.info("websockets package not installed — Binance WS stream disabled. "
                        "Install with: pip install websockets")
            return

        while True:
            if not self._tracked_symbols:
                await asyncio.sleep(5)
                continue
            try:
                await self._binance_connect(websockets)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Binance WS disconnected: {exc}. Reconnecting in 10s…")
                await asyncio.sleep(10)

    async def _binance_connect(self, websockets) -> None:
        # Build stream list: btcusdt@miniTicker, ethusdt@miniTicker, …
        pairs = [f"{s.lower()}usdt" for s in self._tracked_symbols[:50]]
        streams = "/".join(f"{p}@miniTicker" for p in pairs)
        url = f"wss://stream.binance.com:9443/stream?streams={streams}"

        async with websockets.connect(
            url,
            ping_interval=20,
            ssl=self._ssl_context(),
        ) as ws:
            logger.info(f"Binance WS connected — tracking {len(pairs)} pairs")
            async for raw_msg in ws:
                try:
                    msg = json.loads(raw_msg)
                    data = msg.get("data", {})
                    if data.get("e") != "24hrMiniTicker":
                        continue
                    symbol = data["s"].replace("USDT", "")
                    price  = float(data.get("c", 0))
                    if price <= 0:
                        continue
                    snap = PriceSnapshot(
                        symbol         = symbol,
                        asset_class    = AssetClass.CRYPTO,
                        price          = price,
                        change_24h_pct = (
                            (price - float(data.get("o", price))) / float(data.get("o", price)) * 100
                            if float(data.get("o", 0)) > 0 else 0.0
                        ),
                        volume_24h     = float(data.get("q", 0)),   # quote volume in USDT
                        timestamp      = datetime.datetime.utcnow(),
                    )
                    self._last_prices[symbol] = price
                    await self._queue.put(snap)
                except Exception:
                    pass  # Skip malformed ticks silently

    # ── CoinCap WebSocket (fallback when Binance is geo-blocked) ──────────

    async def _coincap_ws_loop(self) -> None:
        """
        Stream real-time price ticks from CoinCap (wss://ws.coincap.io/prices).
        Free, no API key, not geo-restricted — runs alongside Binance WS.
        Whichever connects first wins; if both are up, last-write-wins per symbol.
        """
        try:
            import websockets
        except ImportError:
            return

        while True:
            if not self._tracked_symbols:
                await asyncio.sleep(5)
                continue
            try:
                await self._coincap_connect(websockets)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"CoinCap WS disconnected: {exc}. Reconnecting in 15s…")
                await asyncio.sleep(15)

    async def _coincap_connect(self, websockets) -> None:
        assets = [
            _SYM_TO_COINCAP_ID[s]
            for s in self._tracked_symbols
            if s in _SYM_TO_COINCAP_ID
        ]
        if not assets:
            await asyncio.sleep(30)
            return

        url = f"{_COINCAP_WS}?assets={','.join(assets)}"
        async with websockets.connect(
            url,
            ping_interval=30,
            ssl=self._ssl_context(),
        ) as ws:
            logger.info(f"CoinCap WS connected — tracking {len(assets)} assets")
            async for raw_msg in ws:
                try:
                    data = json.loads(raw_msg)
                    now = datetime.datetime.utcnow()
                    for coin_id, price_str in data.items():
                        sym = _COINCAP_ID_TO_SYM.get(coin_id)
                        if not sym:
                            continue
                        price = float(price_str)
                        if price <= 0:
                            continue
                        snap = PriceSnapshot(
                            symbol      = sym,
                            asset_class = AssetClass.CRYPTO,
                            price       = price,
                            timestamp   = now,
                        )
                        self._last_prices[sym] = price
                        await self._queue.put(snap)
                except Exception:
                    pass

    @staticmethod
    def _ssl_context() -> ssl.SSLContext:
        return ssl.create_default_context(cafile=certifi.where())

    # ── Helpers ───────────────────────────────────────────────────────────

    def get_last_price(self, symbol: str) -> Optional[float]:
        return self._last_prices.get(symbol.upper())

    def tracked_symbols(self) -> list[str]:
        return list(self._tracked_symbols)
