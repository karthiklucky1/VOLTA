"""
Chart Agent
───────────
First multimodal step for VOLTA Finance.

This agent converts OHLCV history into chart-structure signals:
  - breakout / breakdown pressure
  - slope / trend continuation
  - candle-body conviction
  - squeeze / expansion structure
  - support / resistance positioning

It deliberately stays lightweight and deterministic so it can run inside the
existing event pipeline without requiring a heavy CNN/VLM stack.
"""

from __future__ import annotations

import datetime
import logging
from typing import Optional

import numpy as np
import pandas as pd

from ..intelligence.price_history import PRICE_HISTORY
from ..intelligence.technical_analysis import TA
from ..models import AssetClass, EventType, MappedEvent, RawEvent, SourceTier

logger = logging.getLogger("volta.finance.chart_agent")


class ChartAgent:
    def analyze(
        self,
        symbol: str,
        asset_class: AssetClass,
        now: Optional[datetime.datetime] = None,
    ) -> Optional[MappedEvent]:
        """
        Return a chart-derived MappedEvent when the current structure is strong
        enough to matter. Otherwise return None.
        """
        now = now or datetime.datetime.utcnow()
        history_days = 300 if asset_class == AssetClass.STOCK else 140
        df = PRICE_HISTORY.get(symbol, days=history_days)
        if df is None or len(df) < 35:
            return None

        try:
            recent = df.tail(40).copy()
            close = recent["close"].astype(float)
            open_ = recent["open"].astype(float) if "open" in recent.columns else close
            high = recent["high"].astype(float) if "high" in recent.columns else close
            low = recent["low"].astype(float) if "low" in recent.columns else close
            volume = (
                recent["volume"].astype(float)
                if "volume" in recent.columns
                else pd.Series(np.ones(len(close)), index=close.index)
            )
        except Exception as exc:
            logger.debug(f"ChartAgent failed to normalize OHLCV for {symbol}: {exc}")
            return None

        feats = TA.compute(df)
        ta_summary = TA.get_summary(feats)

        slope_score = self._trend_slope(close.tail(20))
        breakout_score = self._breakout_score(high.tail(20), low.tail(20), close.iloc[-1])
        body_score = self._candle_body_score(open_.iloc[-1], high.iloc[-1], low.iloc[-1], close.iloc[-1])
        support_score = self._support_resistance_score(close.tail(20))
        volume_ratio = float(feats.get("volume_ratio", 1.0) or 1.0)
        volume_score = max(-1.0, min(1.0, (volume_ratio - 1.0) / 2.0))
        ta_score = float(ta_summary.get("ta_score", 0.0) or 0.0)
        momentum_5d = max(-1.0, min(1.0, float(feats.get("mom_5d", 0.0) or 0.0) * 8.0))
        squeeze_bonus = 1.0 if float(feats.get("bb_squeeze", 0.0) or 0.0) > 0 else 0.0
        pv_confirm = max(-1.0, min(1.0, float(feats.get("pv_confirm", 0.0) or 0.0)))

        directional = (
            slope_score * 0.28 +
            breakout_score * 0.24 +
            body_score * 0.12 +
            support_score * 0.12 +
            ta_score * 0.12 +
            momentum_5d * 0.08 +
            volume_score * 0.04 +
            pv_confirm * 0.04
        )
        if squeeze_bonus and abs(breakout_score) > 0.18:
            directional += 0.10 * np.sign(breakout_score)
        directional = float(max(-1.0, min(1.0, directional)))

        nonzero_components = [
            c for c in [
                slope_score,
                breakout_score,
                body_score,
                support_score,
                ta_score,
                momentum_5d,
                pv_confirm,
            ]
            if abs(c) > 0.08
        ]
        alignment = 0.5
        if nonzero_components:
            dominant_sign = 1 if directional >= 0 else -1
            aligned = sum(1 for c in nonzero_components if np.sign(c) == dominant_sign)
            alignment = aligned / max(1, len(nonzero_components))

        magnitude = min(
            0.98,
            abs(directional) * 0.80 +
            abs(breakout_score) * 0.22 +
            abs(momentum_5d) * 0.08 +
            max(0.0, volume_score) * 0.08 +
            squeeze_bonus * 0.06,
        )
        novelty = min(
            1.0,
            abs(breakout_score) * 0.60 +
            abs(body_score) * 0.10 +
            max(0.0, volume_score) * 0.15 +
            squeeze_bonus * 0.15,
        )
        trust = min(0.95, 0.62 + alignment * 0.18 + magnitude * 0.12)

        if magnitude < 0.26 or abs(directional) < 0.08:
            return None

        narrative = self._narrative(
            symbol=symbol,
            directional=directional,
            breakout_score=breakout_score,
            slope_score=slope_score,
            volume_ratio=volume_ratio,
            squeeze_bonus=bool(squeeze_bonus),
            ta_summary=ta_summary,
        )
        raw = RawEvent(
            event_id=f"visual_{symbol}_{int(now.timestamp())}",
            source="chart_agent",
            source_tier=SourceTier.TIER_1,
            timestamp=now,
            title=narrative,
            text=(
                f"{narrative} Visual score={directional:+.2f}; "
                f"magnitude={magnitude:.2f}; alignment={alignment:.2f}; "
                f"TA={ta_summary.get('trend', 'mixed')}; volume={volume_ratio:.1f}x."
            ),
            raw={
                "visual_pattern_score": round(directional, 4),
                "magnitude": round(magnitude, 4),
                "alignment": round(alignment, 4),
                "breakout_score": round(breakout_score, 4),
                "slope_score": round(slope_score, 4),
                "volume_ratio": round(volume_ratio, 4),
                "squeeze": bool(squeeze_bonus),
            },
        )

        return MappedEvent(
            event_id=f"{raw.event_id}_{symbol}",
            raw_event=raw,
            symbol=symbol,
            asset_class=asset_class,
            event_type=EventType.VISUAL_PATTERN,
            sentiment=round(directional, 3),
            magnitude=round(magnitude, 3),
            novelty=round(novelty, 3),
            source_tier=SourceTier.TIER_1,
            trust_score=round(trust, 3),
            timestamp=now,
        )

    @staticmethod
    def _trend_slope(close: pd.Series) -> float:
        values = close.astype(float).values
        if len(values) < 8:
            return 0.0
        minimum = float(values.min())
        maximum = float(values.max())
        span = max(maximum - minimum, 1e-9)
        norm = (values - minimum) / span
        x = np.arange(len(norm))
        slope = float(np.polyfit(x, norm, 1)[0])
        return max(-1.0, min(1.0, slope * 10.0))

    @staticmethod
    def _breakout_score(high: pd.Series, low: pd.Series, last_close: float) -> float:
        if len(high) < 10 or len(low) < 10:
            return 0.0
        prior_high = float(high.iloc[:-1].max())
        prior_low = float(low.iloc[:-1].min())
        if last_close > prior_high:
            return min(1.0, (last_close / max(prior_high, 1e-9) - 1.0) * 20.0 + 0.35)
        if last_close < prior_low:
            return max(-1.0, -((prior_low / max(last_close, 1e-9) - 1.0) * 20.0 + 0.35))
        mid = (prior_high + prior_low) / 2.0
        half_range = max((prior_high - prior_low) / 2.0, 1e-9)
        return max(-0.4, min(0.4, (last_close - mid) / half_range))

    @staticmethod
    def _candle_body_score(open_price: float, high_price: float, low_price: float, close_price: float) -> float:
        candle_range = max(high_price - low_price, max(close_price, 1.0) * 0.002)
        body = close_price - open_price
        return max(-1.0, min(1.0, body / candle_range))

    @staticmethod
    def _support_resistance_score(close: pd.Series) -> float:
        values = close.astype(float).values
        if len(values) < 10:
            return 0.0
        latest = float(values[-1])
        recent_high = float(np.max(values[-10:]))
        recent_low = float(np.min(values[-10:]))
        band = max(recent_high - recent_low, 1e-9)
        position = (latest - recent_low) / band
        return max(-1.0, min(1.0, (position - 0.5) * 2.0))

    @staticmethod
    def _narrative(
        symbol: str,
        directional: float,
        breakout_score: float,
        slope_score: float,
        volume_ratio: float,
        squeeze_bonus: bool,
        ta_summary: dict,
    ) -> str:
        direction_word = "bullish" if directional >= 0 else "bearish"
        trend_word = "rising" if slope_score >= 0 else "falling"
        structure = ta_summary.get("trend", "mixed structure")
        if breakout_score > 0.18:
            action = "broke above resistance"
        elif breakout_score < -0.18:
            action = "broke below support"
        elif abs(slope_score) > 0.18:
            action = f"is holding a {trend_word} channel"
        else:
            action = "is coiling in a tight chart range"

        extras = []
        if squeeze_bonus:
            extras.append("volatility squeeze")
        if volume_ratio >= 1.3:
            extras.append(f"volume {volume_ratio:.1f}x average")
        if not extras:
            extras.append(structure)

        return (
            f"Chart agent: {symbol} {action} with {direction_word} structure "
            f"and {', '.join(extras[:2])}."
        )


CHART_AGENT = ChartAgent()
