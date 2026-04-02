"""
Price Store
───────────
Module-level singleton that holds the latest PriceSnapshot for every asset
seen by the collectors. Updated by the engine's price consumer; read by the
dashboard's /api/prices endpoint.
"""

from __future__ import annotations

import datetime
from collections import deque
from typing import Optional

from ..models import PriceSnapshot

_MAX_HISTORY = 120


class PriceStore:
    def __init__(self):
        self._prices: dict[str, PriceSnapshot] = {}
        self._history: dict[str, deque[dict]] = {}

    def update(self, snap: PriceSnapshot) -> None:
        """Store or replace the latest snapshot for this symbol."""
        # Only overwrite if the new snapshot has richer data (has 24h change)
        existing = self._prices.get(snap.symbol)
        if existing is None or snap.change_24h_pct != 0.0 or existing.change_24h_pct == 0.0:
            self._prices[snap.symbol] = snap
        history = self._history.setdefault(snap.symbol, deque(maxlen=_MAX_HISTORY))
        history.append({
            "price": snap.price,
            "change_1h_pct": snap.change_1h_pct,
            "change_24h_pct": snap.change_24h_pct,
            "timestamp": snap.timestamp.isoformat() if isinstance(snap.timestamp, datetime.datetime) else str(snap.timestamp),
        })

    def get_all(self) -> list[PriceSnapshot]:
        """Return all snapshots sorted by |24h change| descending."""
        return sorted(
            self._prices.values(),
            key=lambda s: abs(s.change_24h_pct or 0.0),
            reverse=True,
        )

    def get(self, symbol: str) -> Optional[PriceSnapshot]:
        return self._prices.get(symbol.upper())

    def get_history(self, symbol: str, limit: int = 24) -> list[dict]:
        history = self._history.get(symbol.upper())
        if not history:
            return []
        return list(history)[-limit:]

    def __len__(self) -> int:
        return len(self._prices)


PRICE_STORE = PriceStore()
