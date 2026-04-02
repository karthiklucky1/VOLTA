"""
Order Flow Imbalance Tracker
────────────────────────────
Maintains a lightweight estimate of near-term order-flow pressure.

VOLTA does not have a full L2 collector yet, so this module supports two modes:
  1. Explicit L2 snapshots via `update_order_book()`
  2. A proxy mode via `update_proxy()` using live price/volume snapshots

The proxy mode is intentionally conservative: it is used as a veto/boost signal,
not as a standalone directional model.
"""

from __future__ import annotations

import datetime
import math
from typing import Optional

from ..models import PriceSnapshot


class OrderFlowTracker:
    def __init__(self) -> None:
        self._state: dict[str, dict] = {}
        self._last_price: dict[str, float] = {}
        self._last_volume: dict[str, float] = {}

    def update_order_book(
        self,
        symbol: str,
        bids: list[tuple[float, float]],
        asks: list[tuple[float, float]],
    ) -> None:
        """
        Update with true L2 snapshots.
        `bids` / `asks` are [(price, size), ...] ordered best-first.
        """
        sym = symbol.upper()
        bid_volume = sum(max(0.0, float(size)) for _, size in bids[:10])
        ask_volume = sum(max(0.0, float(size)) for _, size in asks[:10])
        imbalance = self._compute_imbalance(bid_volume, ask_volume)
        confidence = 0.80 if (bid_volume + ask_volume) > 0 else 0.30
        self._state[sym] = {
            "symbol": sym,
            "imbalance": round(imbalance, 4),
            "confidence": round(confidence, 4),
            "pressure": self._pressure_label(imbalance),
            "bid_volume": round(bid_volume, 2),
            "ask_volume": round(ask_volume, 2),
            "source": "level2",
            "updated_at": datetime.datetime.utcnow().isoformat(),
        }

    def update_proxy(self, snap: PriceSnapshot) -> None:
        """
        Infer a short-horizon imbalance from price acceleration and volume impulse.
        This is a proxy until an explicit L2 collector is added.
        """
        sym = snap.symbol.upper()
        prev_price = self._last_price.get(sym)
        prev_volume = self._last_volume.get(sym)
        prev_state = self._state.get(sym)

        if prev_price and prev_price > 0:
            price_return = (float(snap.price) - prev_price) / prev_price
        elif snap.change_1h_pct:
            price_return = float(snap.change_1h_pct) / 100.0
        else:
            price_return = float(snap.change_24h_pct or 0.0) / 2400.0

        if prev_volume and prev_volume > 0 and snap.volume_24h:
            volume_impulse = (float(snap.volume_24h) - prev_volume) / prev_volume
        else:
            volume_impulse = 0.0

        proxy_score = (
            price_return * 45.0 +
            float(snap.change_1h_pct or 0.0) / 6.0 +
            float(snap.change_24h_pct or 0.0) / 18.0 +
            volume_impulse * 0.75
        )
        imbalance = math.tanh(proxy_score)
        if prev_state is not None:
            imbalance = prev_state["imbalance"] * 0.65 + imbalance * 0.35

        confidence = 0.30 + min(
            0.40,
            abs(price_return) * 80.0 + abs(volume_impulse) * 0.12,
        )

        self._state[sym] = {
            "symbol": sym,
            "imbalance": round(float(imbalance), 4),
            "confidence": round(float(confidence), 4),
            "pressure": self._pressure_label(imbalance),
            "bid_volume": None,
            "ask_volume": None,
            "source": "proxy",
            "updated_at": datetime.datetime.utcnow().isoformat(),
        }
        self._last_price[sym] = float(snap.price)
        if snap.volume_24h:
            self._last_volume[sym] = float(snap.volume_24h)

    def get_signal(self, symbol: str) -> dict:
        sym = symbol.upper()
        state = self._state.get(sym)
        if state is None:
            return {
                "symbol": sym,
                "imbalance": 0.0,
                "confidence": 0.0,
                "pressure": "unknown",
                "bid_volume": None,
                "ask_volume": None,
                "source": "unavailable",
                "updated_at": None,
            }
        return dict(state)

    @staticmethod
    def _compute_imbalance(bid_volume: float, ask_volume: float) -> float:
        total = bid_volume + ask_volume
        if total <= 0:
            return 0.0
        return (bid_volume - ask_volume) / total

    @staticmethod
    def _pressure_label(imbalance: float) -> str:
        if imbalance >= 0.30:
            return "buy_pressure"
        if imbalance <= -0.30:
            return "sell_pressure"
        return "balanced"


ORDER_FLOW = OrderFlowTracker()
