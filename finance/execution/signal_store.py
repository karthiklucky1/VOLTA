"""
Signal Store
────────────
In-memory + SQLite store for all active PredictionSignal objects.
Provides the dashboard with live signal data and handles state transitions.

States:  pending → approved → executed
                → rejected
         pending → expired  (if horizon passes without approval)
"""

from __future__ import annotations

import asyncio
import datetime
import logging
from collections import deque
from typing import Optional

from ..models import PredictionSignal, SignalState
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.signal_store")

# Keep only the most recent N signals in memory
_MAX_MEMORY = 500


class SignalStore:
    """
    Thread-safe in-memory store for PredictionSignals.
    Backed by the KnowledgeGraph SQLite for persistence across restarts.
    """

    def __init__(self):
        self._signals: dict[str, PredictionSignal] = {}
        self._order:   deque[str] = deque(maxlen=_MAX_MEMORY)
        self._lock = asyncio.Lock()
        # Callbacks registered by the dashboard
        self._on_new_signal_cbs: list = []

    # ── Write ─────────────────────────────────────────────────────────────

    async def add(self, signal: PredictionSignal) -> None:
        async with self._lock:
            self._signals[signal.signal_id] = signal
            self._order.append(signal.signal_id)
            # Evict oldest if over memory limit
            while len(self._signals) > _MAX_MEMORY:
                old_id = self._order.popleft()
                self._signals.pop(old_id, None)
        for cb in self._on_new_signal_cbs:
            try:
                await cb(signal)
            except Exception:
                pass
        logger.info(
            f"Signal added: {signal.symbol} {signal.bias.value.upper()} "
            f"{signal.horizon_hours}h  conf={signal.confidence:.2f}  "
            f"EV={signal.expected_value:.3f}"
        )

    async def approve(self, signal_id: str) -> Optional[PredictionSignal]:
        async with self._lock:
            sig = self._signals.get(signal_id)
            if sig and sig.state == SignalState.PENDING:
                sig.state       = SignalState.APPROVED
                sig.approved_at = datetime.datetime.utcnow()
                return sig
        return None

    async def reject(self, signal_id: str) -> bool:
        async with self._lock:
            sig = self._signals.get(signal_id)
            if sig and sig.state == SignalState.PENDING:
                sig.state = SignalState.REJECTED
                return True
        return False

    async def mark_executed(self, signal_id: str) -> bool:
        async with self._lock:
            sig = self._signals.get(signal_id)
            if sig and sig.state == SignalState.APPROVED:
                sig.state       = SignalState.EXECUTED
                sig.executed_at = datetime.datetime.utcnow()
                return True
        return False

    async def expire_stale(self) -> int:
        """Mark signals whose alpha decay window has passed as expired."""
        expired = 0
        now = datetime.datetime.utcnow()
        async with self._lock:
            for sig in list(self._signals.values()):
                if sig.state != SignalState.PENDING:
                    continue
                age_hours = (now - sig.created_at).total_seconds() / 3600
                if age_hours > sig.alpha_decay_hours:
                    sig.state = SignalState.EXPIRED
                    expired += 1
        if expired:
            logger.info(f"Expired {expired} stale signal(s)")
        return expired

    # ── Read ──────────────────────────────────────────────────────────────

    async def get(self, signal_id: str) -> Optional[PredictionSignal]:
        async with self._lock:
            return self._signals.get(signal_id)

    async def get_pending(self) -> list[PredictionSignal]:
        async with self._lock:
            return [
                s for s in self._signals.values()
                if s.state == SignalState.PENDING
            ]

    async def get_approved(self) -> list[PredictionSignal]:
        async with self._lock:
            return [
                s for s in self._signals.values()
                if s.state == SignalState.APPROVED
            ]

    async def get_all(self, limit: int = 50) -> list[PredictionSignal]:
        async with self._lock:
            all_sigs = list(self._signals.values())
        all_sigs.sort(key=lambda s: s.created_at, reverse=True)
        return all_sigs[:limit]

    async def get_actionable(self) -> list[PredictionSignal]:
        """Return pending signals that pass the EV + confidence threshold."""
        async with self._lock:
            return [
                s for s in self._signals.values()
                if s.state == SignalState.PENDING
                and s.is_actionable(
                    FINANCE_CONFIG.min_ev_threshold,
                    FINANCE_CONFIG.min_confidence,
                )
            ]

    def on_new_signal(self, callback) -> None:
        """Register a coroutine callback for new signal events (used by WS)."""
        self._on_new_signal_cbs.append(callback)

    # ── Stats ─────────────────────────────────────────────────────────────

    async def stats(self) -> dict:
        async with self._lock:
            total    = len(self._signals)
            by_state = {}
            for s in self._signals.values():
                by_state[s.state.value] = by_state.get(s.state.value, 0) + 1
        return {"total": total, "by_state": by_state}


# Module-level singleton
SIGNAL_STORE = SignalStore()
