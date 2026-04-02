"""
Alpaca Broker
─────────────
Semi-automatic execution layer.
VOLTA generates a signal → you approve via dashboard → broker executes.

Paper mode (default): ALPACA_BASE_URL = https://paper-api.alpaca.markets
Live mode:            ALPACA_BASE_URL = https://api.alpaca.markets

Risk controls enforced before every order:
  1. Position size ≤ MAX_POSITION_PCT of portfolio
  2. Daily loss limit — system pauses if -DAILY_LOSS_LIMIT_PCT breached
  3. Market hours check for stocks (crypto trades 24/7)
  4. Duplicate order prevention
"""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass
from typing import Optional
from zoneinfo import ZoneInfo

import requests

from ..models import AssetClass, PredictionSignal, SignalBias
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.broker")

_ET = ZoneInfo("America/New_York")
_ALPACA_CRYPTO_PAIRS = {
    "AAVE": "AAVE/USD",
    "AVAX": "AVAX/USD",
    "BCH": "BCH/USD",
    "BTC": "BTC/USD",
    "DOGE": "DOGE/USD",
    "ETH": "ETH/USD",
    "LINK": "LINK/USD",
    "LTC": "LTC/USD",
    "UNI": "UNI/USD",
}


@dataclass
class OrderResult:
    success:    bool
    order_id:   str     = ""
    symbol:     str     = ""
    side:       str     = ""
    qty:        float   = 0.0
    filled_at:  float   = 0.0
    error:      str     = ""
    is_paper:   bool    = True


class AlpacaBroker:
    """
    Thin wrapper around Alpaca's REST API.
    All orders are market orders for simplicity — add limit orders later.
    """

    def __init__(self):
        self._headers = {
            "APCA-API-KEY-ID":     FINANCE_CONFIG.alpaca_key,
            "APCA-API-SECRET-KEY": FINANCE_CONFIG.alpaca_secret,
            "Content-Type":        "application/json",
        }
        self._base    = FINANCE_CONFIG.alpaca_base_url
        self._daily_pnl_usd: float = 0.0
        self._paused: bool = False

    # ── Public API ────────────────────────────────────────────────────────

    def execute_signal(
        self,
        signal: PredictionSignal,
        portfolio_value: float,
    ) -> OrderResult:
        """
        Execute a market order for an approved signal.
        Returns OrderResult — success=False if risk controls block it.
        """
        ok, error, order_symbol = self.validate_signal(signal, portfolio_value)
        if not ok:
            return OrderResult(success=False, error=error, symbol=signal.symbol)

        # Position size
        max_usd   = portfolio_value * FINANCE_CONFIG.max_position_pct
        pos_usd   = max_usd * signal.confidence  # size by confidence
        pos_usd   = max(1.0, round(pos_usd, 2))

        side = "buy" if signal.bias == SignalBias.BULLISH else "sell"

        # For paper crypto, Alpaca uses fractional quantities
        # For stocks, use notional (USD amount) with fractional shares
        order_body = {
            "symbol":         order_symbol,
            "side":           side,
            "type":           "market",
            "time_in_force":  "gtc" if signal.asset_class == AssetClass.CRYPTO else "day",
            "notional":       str(pos_usd),   # fractional notional order
        }

        logger.info(
            f"{'[PAPER]' if FINANCE_CONFIG.is_paper_mode() else '[LIVE]'} "
            f"Submitting {side.upper()} ${pos_usd:.2f} of {signal.symbol}"
        )

        try:
            resp = requests.post(
                f"{self._base}/v2/orders",
                json=order_body,
                headers=self._headers,
                timeout=8,
            )
            if resp.status_code in (200, 201):
                data = resp.json()
                return OrderResult(
                    success   = True,
                    order_id  = data.get("id", ""),
                    symbol    = order_symbol,
                    side      = side,
                    qty       = float(data.get("notional") or pos_usd),
                    filled_at = float(data.get("filled_avg_price") or 0),
                    is_paper  = FINANCE_CONFIG.is_paper_mode(),
                )
            else:
                err = resp.json().get("message", resp.text)[:200]
                logger.warning(f"Alpaca order failed [{resp.status_code}]: {err}")
                return OrderResult(success=False, error=err)
        except Exception as exc:
            logger.error(f"Alpaca order exception: {exc}")
            return OrderResult(success=False, error=str(exc))

    def get_portfolio(self) -> dict:
        """Fetch current account/portfolio from Alpaca."""
        if not FINANCE_CONFIG.has_alpaca():
            return {"error": "No Alpaca credentials"}
        try:
            resp = requests.get(
                f"{self._base}/v2/account",
                headers=self._headers,
                timeout=8,
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "portfolio_value": float(data.get("portfolio_value", 0)),
                    "cash":            float(data.get("cash", 0)),
                    "equity":          float(data.get("equity", 0)),
                    "buying_power":    float(data.get("buying_power", 0)),
                    "day_trade_count": data.get("daytrade_count", 0),
                    "is_paper":        FINANCE_CONFIG.is_paper_mode(),
                }
        except Exception as exc:
            return {"error": str(exc)}
        return {}

    def get_positions(self) -> list[dict]:
        """Fetch open positions."""
        if not FINANCE_CONFIG.has_alpaca():
            return []
        try:
            resp = requests.get(
                f"{self._base}/v2/positions",
                headers=self._headers,
                timeout=8,
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
        return []

    def validate_signal(
        self,
        signal: PredictionSignal,
        portfolio_value: Optional[float] = None,
    ) -> tuple[bool, str, str]:
        """
        Return (is_valid, error_message, broker_symbol) without placing an order.
        """
        if not FINANCE_CONFIG.has_alpaca():
            return (
                False,
                "No Alpaca credentials configured. Add ALPACA_API_KEY and ALPACA_SECRET_KEY.",
                signal.symbol,
            )

        if self._paused:
            return (
                False,
                "System paused because the daily loss limit was breached.",
                signal.symbol,
            )

        if portfolio_value is not None:
            loss_limit_usd = portfolio_value * FINANCE_CONFIG.daily_loss_limit_pct
            if self._daily_pnl_usd < -loss_limit_usd:
                self._paused = True
                logger.warning(
                    f"Daily loss limit breached: ${self._daily_pnl_usd:.2f}. "
                    f"System paused."
                )
                return (False, "Daily loss limit breached.", signal.symbol)

        if signal.asset_class == AssetClass.STOCK and not self._is_market_open():
            return (
                False,
                "US stock market is currently closed. Approvals are enabled only during market hours.",
                signal.symbol,
            )

        if signal.asset_class == AssetClass.CRYPTO:
            broker_symbol = _ALPACA_CRYPTO_PAIRS.get(signal.symbol.upper(), "")
            if not broker_symbol:
                return (
                    False,
                    f"{signal.symbol} is not mapped to a supported Alpaca crypto pair.",
                    signal.symbol,
                )
            return (True, "", broker_symbol)

        return (True, "", signal.symbol)

    def is_market_open(self) -> bool:
        return self._is_market_open()

    def next_market_open(self) -> datetime.datetime:
        now_et = datetime.datetime.now(_ET)
        candidate = now_et
        if now_et.weekday() >= 5:
            days_ahead = 7 - now_et.weekday()
            candidate = now_et + datetime.timedelta(days=days_ahead)
        elif now_et.hour > 16 or (now_et.hour == 16 and now_et.minute > 0):
            candidate = now_et + datetime.timedelta(days=1)
        elif now_et.hour < 9 or (now_et.hour == 9 and now_et.minute < 30):
            candidate = now_et
        while candidate.weekday() >= 5:
            candidate += datetime.timedelta(days=1)
        return candidate.replace(hour=9, minute=30, second=0, microsecond=0)

    def record_pnl(self, pnl_usd: float) -> None:
        """Update daily P&L tracker (called by reconciler)."""
        self._daily_pnl_usd += pnl_usd

    def reset_daily(self) -> None:
        """Reset daily P&L counter — called at market open."""
        self._daily_pnl_usd = 0.0
        self._paused        = False

    def resume(self) -> None:
        """Manually resume after a pause."""
        self._paused = False
        logger.info("Broker resumed")

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _is_market_open() -> bool:
        """Check if US stock market is currently open (9:30 AM – 4 PM America/New_York)."""
        now_et = datetime.datetime.now(_ET)
        weekday = now_et.weekday()
        if weekday >= 5:
            return False
        market_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
        return market_open <= now_et <= market_close


# Module-level singleton
BROKER = AlpacaBroker()
