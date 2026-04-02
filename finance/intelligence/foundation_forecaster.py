"""
Foundation Forecast Adapter
───────────────────────────
Provides a pluggable interface for TSFM-style forecasts.

Today the default backend is a local surrogate that uses cached history and
recent live prices to produce a distributional forecast. When Chronos/Moirai
runtime support is added, this module is the only place that needs to change.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..config import FINANCE_CONFIG
from ..execution.price_store import PRICE_STORE
from ..models import AssetClass, MarketRegime
from .price_history import PRICE_HISTORY
from .technical_analysis import TA


class FoundationForecaster:
    def forecast(
        self,
        symbol: str,
        asset_class: AssetClass,
        horizon_hours: int,
        regime: MarketRegime,
        ta_features: Optional[dict] = None,
    ) -> dict:
        requested_backend = FINANCE_CONFIG.tsfm_backend
        if requested_backend in {"chronos", "chronos2", "moirai", "moirai2"}:
            # Runtime hook reserved for a real TSFM integration.
            # We fall back cleanly until the dependency is installed.
            base = self._surrogate(symbol, asset_class, horizon_hours, regime, ta_features)
            base["backend_requested"] = requested_backend
            base["backend_active"] = "surrogate"
            base["note"] = f"{requested_backend} adapter not installed; using local surrogate"
            return base

        base = self._surrogate(symbol, asset_class, horizon_hours, regime, ta_features)
        base["backend_requested"] = requested_backend
        base["backend_active"] = "surrogate"
        return base

    def _surrogate(
        self,
        symbol: str,
        asset_class: AssetClass,
        horizon_hours: int,
        regime: MarketRegime,
        ta_features: Optional[dict],
    ) -> dict:
        if horizon_hours <= 1:
            return self._intraday_surrogate(symbol, asset_class, horizon_hours, regime)

        df = PRICE_HISTORY.get_cached(symbol, days=max(120, horizon_hours // 24 * 90))
        if df is None or len(df) < 30:
            return self._neutral(symbol, "cached_history_unavailable")

        close = df["close"].astype(float)
        returns = close.pct_change().dropna()
        if len(returns) < 20:
            return self._neutral(symbol, "insufficient_history")

        ta = ta_features or TA.compute(df)
        horizon_days = max(1.0, horizon_hours / 24.0)
        drift = float(returns.tail(21).mean() * horizon_days)
        medium_drift = float(returns.tail(63).mean() * min(horizon_days, 5.0))
        vol = float(returns.tail(21).std() * math.sqrt(horizon_days))
        trend = (
            float(ta.get("price_vs_sma50", 0.0)) * 0.35 +
            float(ta.get("price_vs_sma200", 0.0)) * 0.40 +
            float(ta.get("mom_21d", 0.0)) * 0.25
        )
        regime_mult = {
            MarketRegime.MOMENTUM: 1.15,
            MarketRegime.CALM: 1.00,
            MarketRegime.MEAN_REVERT: 0.85,
            MarketRegime.VOLATILE: 0.75,
            MarketRegime.CHAOTIC: 0.60,
        }.get(regime, 1.0)

        expected_move_pct = (drift * 100.0 + medium_drift * 35.0 + trend * 120.0) * regime_mult
        interval_pct = max(abs(expected_move_pct) * 0.70, vol * 100.0 * 1.65, 1.0)
        scale = max(interval_pct / 2.2, 0.8)
        p_up = 1.0 / (1.0 + math.exp(-expected_move_pct / scale))
        confidence = 0.40 + min(0.42, abs(expected_move_pct) / (interval_pct + 1e-6) * 0.35)

        return {
            "symbol": symbol.upper(),
            "asset_class": asset_class.value,
            "p_up": round(float(p_up), 4),
            "p_down": round(float(1.0 - p_up), 4),
            "confidence": round(float(confidence), 4),
            "expected_move_pct": round(float(expected_move_pct), 2),
            "interval_pct": round(float(interval_pct), 2),
            "source": "tsfm_surrogate",
            "note": "cached temporal distributional surrogate",
        }

    def _intraday_surrogate(
        self,
        symbol: str,
        asset_class: AssetClass,
        horizon_hours: int,
        regime: MarketRegime,
    ) -> dict:
        history = PRICE_STORE.get_history(symbol, limit=24)
        if len(history) < 6:
            return self._neutral(symbol, "intraday_history_unavailable")

        changes = []
        for row in history:
            change_1h = row.get("change_1h_pct")
            change_24h = row.get("change_24h_pct")
            if change_1h:
                changes.append(float(change_1h))
            elif change_24h:
                changes.append(float(change_24h) / 24.0)

        if len(changes) < 4:
            return self._neutral(symbol, "intraday_change_series_too_small")

        arr = np.asarray(changes[-12:], dtype=float)
        trend = float(arr.mean())
        burst = float(arr[-1] - np.median(arr))
        vol = float(np.std(arr))
        regime_mult = {
            MarketRegime.MOMENTUM: 1.05,
            MarketRegime.CALM: 1.00,
            MarketRegime.MEAN_REVERT: 0.92,
            MarketRegime.VOLATILE: 0.82,
            MarketRegime.CHAOTIC: 0.68,
        }.get(regime, 1.0)

        expected_move_pct = (trend * 0.7 + burst * 0.35) * regime_mult
        interval_pct = max(vol * 1.8, abs(expected_move_pct) * 1.5, 0.35)
        scale = max(interval_pct / 2.0, 0.25)
        p_up = 1.0 / (1.0 + math.exp(-expected_move_pct / scale))
        confidence = 0.36 + min(0.35, abs(expected_move_pct) / (interval_pct + 1e-6) * 0.32)

        return {
            "symbol": symbol.upper(),
            "asset_class": asset_class.value,
            "p_up": round(float(p_up), 4),
            "p_down": round(float(1.0 - p_up), 4),
            "confidence": round(float(confidence), 4),
            "expected_move_pct": round(float(expected_move_pct), 2),
            "interval_pct": round(float(interval_pct), 2),
            "source": "tsfm_surrogate_intraday",
            "note": f"intraday surrogate for {horizon_hours}h horizon",
        }

    @staticmethod
    def _neutral(symbol: str, note: str) -> dict:
        return {
            "symbol": symbol.upper(),
            "asset_class": "",
            "p_up": 0.5,
            "p_down": 0.5,
            "confidence": 0.0,
            "expected_move_pct": 0.0,
            "interval_pct": 1.0,
            "source": "tsfm_unavailable",
            "note": note,
            "backend_requested": FINANCE_CONFIG.tsfm_backend,
            "backend_active": "none",
        }


FOUNDATION_FORECASTER = FoundationForecaster()
