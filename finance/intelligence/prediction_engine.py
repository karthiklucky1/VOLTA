"""
Adaptive Distributional Prediction Engine
─────────────────────────────────────────
Combines several complementary experts:
  - Bayesian event prior from the knowledge graph
  - Local ML classifier on engineered features
  - TSFM-style temporal forecaster adapter
  - Graph contagion confirmation
  - Order-flow imbalance veto/boost

The final output is routed through a regime-aware expert gate and calibrated
with multi-horizon split conformal prediction.
"""

from __future__ import annotations

import datetime
import logging
import statistics
import uuid
from typing import Optional

from ..config import FINANCE_CONFIG
from ..ml.ml_model import ML_MODEL
from ..models import (
    AssetClass,
    EventType,
    MappedEvent,
    MarketRegime,
    PredictionSignal,
    SignalBias,
    SourceTier,
)
from .conformal_predictor import CONFORMAL
from .correlation_graph import CORR_GRAPH
from .feature_engineer import FEATURE_ENG
from .foundation_forecaster import FOUNDATION_FORECASTER
from .knowledge_graph import BaseRate, KNOWLEDGE_GRAPH
from .order_flow import ORDER_FLOW
from .price_history import PRICE_HISTORY
from .regime_router import ROUTER
from .technical_analysis import TA

logger = logging.getLogger("volta.finance.prediction")

_TIER_WEIGHT = {
    SourceTier.TIER_1: 1.00,
    SourceTier.TIER_2: 0.75,
    SourceTier.TIER_3: 0.25,
}

_TRADING_COST_PCT = 0.15

_ALPHA_DECAY = {
    "hack_exploit": 2,
    "earnings_beat": 6,
    "earnings_miss": 6,
    "regulatory_approve": 12,
    "regulatory_reject": 12,
    "etf_approval": 24,
    "macro_shock": 4,
    "whale_movement": 3,
    "guidance_raise": 8,
    "guidance_cut": 8,
    "price_action": 2,
    "visual_pattern": 8,
    "general_news": 1,
}

_REGIME_CONFIDENCE_MULT = {
    MarketRegime.MOMENTUM: 1.05,
    MarketRegime.CALM: 1.00,
    MarketRegime.MEAN_REVERT: 0.94,
    MarketRegime.VOLATILE: 0.88,
    MarketRegime.CHAOTIC: 0.72,
}


class PredictionEngine:
    def predict(
        self,
        symbol: str,
        asset_class: AssetClass,
        events: list[MappedEvent],
        horizon_hours: int = 24,
        regime: MarketRegime = MarketRegime.CALM,
    ) -> Optional[PredictionSignal]:
        if not events:
            return None

        aggregate = self._aggregate_events(events)
        if aggregate["total_weight"] < 0.01:
            return None

        dominant_event = aggregate["dominant_event"]
        base_rate = KNOWLEDGE_GRAPH.get_base_rate(
            dominant_event.event_type,
            asset_class,
            horizon_hours,
        )
        bayes = self._bayesian_expert(
            base_rate=base_rate,
            net_sentiment=aggregate["net_sentiment"],
            horizon_hours=horizon_hours,
            regime=regime,
        )

        abs_move = (
            float(base_rate.mean_abs_move_pct)
            if base_rate is not None else
            max(abs(bayes["expected_move_pct"]), 1.25)
        )
        direction_hint = "BUY" if bayes["p_up"] >= bayes["p_down"] else "SELL"

        graph_context = CORR_GRAPH.check_confirmation(symbol, direction_hint, n_peers=3)
        graph_expert = self._graph_expert(graph_context, direction_hint, abs_move)

        flow_context = (
            ORDER_FLOW.get_signal(symbol)
            if FINANCE_CONFIG.enable_order_flow else
            ORDER_FLOW.get_signal("__disabled__")
        )
        flow_expert = self._flow_expert(flow_context, abs_move)

        ta_features = self._load_ta_features(symbol)
        features = self._build_ml_features(
            symbol=symbol,
            asset_class=asset_class,
            regime=regime,
            dominant_event=dominant_event,
            aggregate=aggregate,
            ta_features=ta_features,
            base_rate=base_rate,
            model_confidence=bayes["confidence"],
        )
        atr_pct = float(ta_features.get("atr_pct", max(abs_move / 100.0, 0.01)))
        ml_prediction = ML_MODEL.predict(features, atr_pct=atr_pct)
        ml_expert = self._ml_expert(ml_prediction)

        foundation_context = (
            FOUNDATION_FORECASTER.forecast(
                symbol=symbol,
                asset_class=asset_class,
                horizon_hours=horizon_hours,
                regime=regime,
                ta_features=ta_features,
            )
            if FINANCE_CONFIG.enable_foundation_adapter else
            FOUNDATION_FORECASTER._neutral(symbol, "foundation_adapter_disabled")
        )
        foundation_expert = self._foundation_expert(foundation_context)

        route = ROUTER.route(
            regime=regime,
            horizon_hours=horizon_hours,
            event_strength=abs(aggregate["net_sentiment"]),
            has_price_action=EventType.PRICE_ACTION.value in aggregate["event_types_seen"],
            has_visual_pattern=EventType.VISUAL_PATTERN.value in aggregate["event_types_seen"],
            has_macro=EventType.MACRO_SHOCK.value in aggregate["event_types_seen"],
            graph_score=float(graph_context.get("confirmation_score", 0.5)),
            flow_imbalance=float(flow_context.get("imbalance", 0.0)),
            conflict_count=len(aggregate["conflicts"]),
        )

        experts = {
            "bayes": bayes,
            "ml": ml_expert,
            "foundation": foundation_expert,
            "graph": graph_expert,
            "flow": flow_expert,
        }
        combined = self._combine_experts(
            experts=experts,
            weights=route["weights"],
            regime=regime,
            conflict_count=len(aggregate["conflicts"]),
            event_strength=abs(aggregate["net_sentiment"]),
        )

        up_prob = combined["up_prob"]
        down_prob = combined["down_prob"]
        neutral_prob = combined["neutral_prob"]
        raw_confidence = combined["raw_confidence"]
        expected_move = combined["expected_move_pct"]

        conformal = (
            CONFORMAL.calibrate(
                signal_id=f"pre_{uuid.uuid4().hex[:10]}",
                horizon_hours=horizon_hours,
                raw_up_prob=max(up_prob, down_prob, neutral_prob),
                raw_confidence=raw_confidence,
                expected_move_pct=expected_move,
            )
            if FINANCE_CONFIG.enable_conformal else
            {
                "calibrated_confidence": raw_confidence,
                "conformal_interval_pct": [
                    round(expected_move - abs_move * 0.5, 2),
                    round(expected_move + abs_move * 0.5, 2),
                ],
                "coverage_guarantee_pct": None,
                "cal_set_size": 0,
                "is_conformal": False,
                "q_hat": None,
            }
        )
        confidence = float(conformal["calibrated_confidence"])
        interval = list(conformal["conformal_interval_pct"])
        move_ci = max(0.25, abs(interval[1] - interval[0]) / 2.0)

        if up_prob > down_prob + 0.08:
            bias = SignalBias.BULLISH
        elif down_prob > up_prob + 0.08:
            bias = SignalBias.BEARISH
        else:
            bias = SignalBias.NEUTRAL

        move_for_ev = max(abs(expected_move), abs_move * 0.6, 0.5)
        if bias == SignalBias.BULLISH:
            ev_score = (up_prob * move_for_ev - down_prob * move_for_ev * 0.60 - _TRADING_COST_PCT) / 100.0
        elif bias == SignalBias.BEARISH:
            ev_score = (down_prob * move_for_ev - up_prob * move_for_ev * 0.60 - _TRADING_COST_PCT) / 100.0
        else:
            ev_score = -_TRADING_COST_PCT / 100.0

        alpha_decay = _ALPHA_DECAY.get(dominant_event.event_type.value, 3)
        if confidence < FINANCE_CONFIG.min_confidence:
            logger.debug(
                f"Signal for {symbol} below confidence threshold "
                f"({confidence:.2f} < {FINANCE_CONFIG.min_confidence})"
            )
            return None

        top_drivers = self._build_driver_labels(
            event_drivers=aggregate["driver_labels"],
            flow_context=flow_context,
            graph_context=graph_context,
            foundation_context=foundation_context,
            route_reason=route["reason"],
            ml_prediction=ml_prediction,
        )
        modality_tags = self._derive_modalities(events)
        if FINANCE_CONFIG.enable_conformal and "Calibrated" not in modality_tags:
            modality_tags.append("Calibrated")

        signal = PredictionSignal(
            signal_id=f"sig_{uuid.uuid4().hex[:12]}",
            symbol=symbol,
            asset_class=asset_class,
            horizon_hours=horizon_hours,
            bias=bias,
            up_prob=round(up_prob, 3),
            down_prob=round(down_prob, 3),
            neutral_prob=round(neutral_prob, 3),
            confidence=round(confidence, 3),
            raw_confidence=round(raw_confidence, 3),
            calibrated_confidence=round(confidence, 3),
            expected_move_pct=round(expected_move, 2),
            move_ci_pct=round(move_ci, 2),
            expected_value=round(ev_score, 4),
            conformal_interval_pct=[round(float(interval[0]), 2), round(float(interval[1]), 2)],
            coverage_guarantee_pct=conformal["coverage_guarantee_pct"],
            calibration_set_size=int(conformal["cal_set_size"]),
            is_conformal=bool(conformal["is_conformal"]),
            regime=regime,
            alpha_decay_hours=float(alpha_decay),
            top_drivers=top_drivers,
            modality_tags=modality_tags[:4],
            conflicts=aggregate["conflicts"],
            source_events=[e.event_id for e in events],
            expert_weights=route["weights"],
            expert_confidences={
                name: round(float(expert["confidence"]), 4)
                for name, expert in experts.items()
            },
            routing_regime=route["regime"],
            routing_reason=route["reason"],
            graph_context=graph_context,
            order_flow=flow_context,
            foundation_context=foundation_context,
            created_at=datetime.datetime.utcnow(),
        )

        KNOWLEDGE_GRAPH.log_signal({
            "signal_id": signal.signal_id,
            "symbol": symbol,
            "asset_class": asset_class.value,
            "horizon_hours": horizon_hours,
            "bias": bias.value,
            "up_prob": up_prob,
            "down_prob": down_prob,
            "confidence": confidence,
            "expected_move": expected_move,
            "created_at": signal.created_at.isoformat(),
            "state": "pending",
            "drivers_json": str(top_drivers),
        })

        return signal

    def _aggregate_events(self, events: list[MappedEvent]) -> dict:
        weighted_sentiment = 0.0
        total_weight = 0.0
        max_magnitude = 0.0
        event_types_seen: set[str] = set()
        key_drivers: list[tuple[float, str]] = []
        conflicts: list[str] = []
        novelty_values: list[float] = []
        tier_values: list[float] = []

        for ev in events:
            tier_w = _TIER_WEIGHT.get(ev.source_tier, 0.25)
            ev_weight = tier_w * ev.magnitude * ev.trust_score
            weighted_sentiment += ev.sentiment * ev_weight
            total_weight += ev_weight
            max_magnitude = max(max_magnitude, ev.magnitude)
            event_types_seen.add(ev.event_type.value)
            novelty_values.append(float(ev.novelty))
            tier_values.append(self._source_tier_value(ev.source_tier))

            is_driver = abs(ev.sentiment) >= 0.3 and ev.magnitude >= 0.3
            if ev.event_type == EventType.VISUAL_PATTERN:
                is_driver = is_driver or (abs(ev.sentiment) >= 0.22 and ev.magnitude >= 0.26)
            if is_driver:
                direction_label = "UP" if ev.sentiment > 0 else "DOWN"
                driver_str = (
                    f"[Tier {ev.source_tier.value}] {ev.raw_event.source}: "
                    f"{ev.raw_event.title[:72]} ({direction_label})"
                )
                key_drivers.append((abs(ev.sentiment) * ev_weight, driver_str))

        net_sentiment = weighted_sentiment / total_weight if total_weight else 0.0
        bullish = [e for e in events if e.sentiment > 0.3]
        bearish = [e for e in events if e.sentiment < -0.3]
        if bullish and bearish:
            conflicts.append(
                f"Conflicting signals: {len(bullish)} bullish vs {len(bearish)} bearish sources"
            )

        key_drivers.sort(reverse=True)
        seen_drivers: set[str] = set()
        driver_labels: list[str] = []
        for _, driver in key_drivers:
            if driver in seen_drivers:
                continue
            seen_drivers.add(driver)
            driver_labels.append(driver)
            if len(driver_labels) >= 4:
                break

        return {
            "net_sentiment": net_sentiment,
            "total_weight": total_weight,
            "max_magnitude": max_magnitude,
            "event_types_seen": event_types_seen,
            "dominant_event": max(events, key=lambda e: e.magnitude * e.trust_score),
            "driver_labels": driver_labels,
            "conflicts": conflicts,
            "avg_novelty": sum(novelty_values) / len(novelty_values) if novelty_values else 0.5,
            "avg_source_tier": sum(tier_values) / len(tier_values) if tier_values else 0.5,
        }

    def _bayesian_expert(
        self,
        *,
        base_rate: Optional[BaseRate],
        net_sentiment: float,
        horizon_hours: int,
        regime: MarketRegime,
    ) -> dict:
        if base_rate:
            base_up_prob = float(base_rate.up_frequency)
            base_dn_prob = float(base_rate.down_frequency)
            signal_strength = abs(net_sentiment)
            if net_sentiment > 0:
                likelihood_up = 0.5 + signal_strength * 0.5
                likelihood_dn = 1.0 - likelihood_up
            else:
                likelihood_dn = 0.5 + signal_strength * 0.5
                likelihood_up = 1.0 - likelihood_dn

            raw_up = base_up_prob * likelihood_up
            raw_dn = base_dn_prob * likelihood_dn
            raw_total = raw_up + raw_dn + 0.001
            up_prob = raw_up / raw_total
            down_prob = raw_dn / raw_total
            expected_move = float(base_rate.mean_move_pct) * (1 + net_sentiment * 0.5)
            base_bonus = 0.10 if base_rate.sample_count >= 20 else 0.0
        else:
            up_prob = 0.5 + net_sentiment * 0.4
            down_prob = 1.0 - up_prob
            expected_move = net_sentiment * 3.0
            base_bonus = 0.0

        signal_conf = min(1.0, abs(net_sentiment) * 1.45)
        confidence = (
            signal_conf * 0.55 +
            base_bonus +
            0.18
        ) * _REGIME_CONFIDENCE_MULT.get(regime, 1.0)
        confidence = self._clamp(confidence, 0.10, 0.92)

        return {
            "p_up": self._clamp(up_prob, 0.05, 0.95),
            "p_down": self._clamp(down_prob, 0.05, 0.95),
            "confidence": confidence,
            "expected_move_pct": expected_move,
            "source": f"bayes_h{horizon_hours}",
        }

    @staticmethod
    def _graph_expert(graph_context: dict, direction_hint: str, abs_move: float) -> dict:
        score = float(graph_context.get("confirmation_score", 0.5))
        signed_support = score - 0.5
        if graph_context.get("divergence_flag"):
            signed_support -= 0.15
        if direction_hint == "SELL":
            signed_support *= -1.0
        p_up = 0.5 + signed_support * 0.55
        return {
            "p_up": PredictionEngine._clamp(p_up, 0.08, 0.92),
            "p_down": PredictionEngine._clamp(1.0 - p_up, 0.08, 0.92),
            "confidence": PredictionEngine._clamp(0.32 + abs(signed_support) * 0.70, 0.10, 0.85),
            "expected_move_pct": abs_move * signed_support * 0.80,
            "source": "graph",
        }

    @staticmethod
    def _flow_expert(flow_context: dict, abs_move: float) -> dict:
        imbalance = float(flow_context.get("imbalance", 0.0))
        confidence = float(flow_context.get("confidence", 0.0))
        p_up = 0.5 + imbalance * 0.35
        return {
            "p_up": PredictionEngine._clamp(p_up, 0.08, 0.92),
            "p_down": PredictionEngine._clamp(1.0 - p_up, 0.08, 0.92),
            "confidence": PredictionEngine._clamp(0.15 + confidence, 0.05, 0.82),
            "expected_move_pct": abs_move * imbalance * 0.65,
            "source": "order_flow",
        }

    @staticmethod
    def _ml_expert(ml_prediction: dict) -> dict:
        p_up = float(ml_prediction.get("p_up", 0.5))
        p_down = float(ml_prediction.get("p_down", 0.5))
        confidence = float(ml_prediction.get("confidence", 0.0))
        signed_prob = p_up - p_down
        magnitude_pct = abs(float(ml_prediction.get("magnitude", 0.0))) * 100.0
        expected_move = signed_prob * max(magnitude_pct, 0.75)
        return {
            "p_up": PredictionEngine._clamp(p_up, 0.05, 0.95),
            "p_down": PredictionEngine._clamp(p_down, 0.05, 0.95),
            "confidence": PredictionEngine._clamp(confidence, 0.05, 0.90),
            "expected_move_pct": expected_move,
            "source": str(ml_prediction.get("source", "ml")),
        }

    @staticmethod
    def _foundation_expert(foundation_context: dict) -> dict:
        return {
            "p_up": PredictionEngine._clamp(float(foundation_context.get("p_up", 0.5)), 0.05, 0.95),
            "p_down": PredictionEngine._clamp(float(foundation_context.get("p_down", 0.5)), 0.05, 0.95),
            "confidence": PredictionEngine._clamp(float(foundation_context.get("confidence", 0.0)), 0.05, 0.88),
            "expected_move_pct": float(foundation_context.get("expected_move_pct", 0.0)),
            "source": str(foundation_context.get("source", "foundation")),
        }

    def _combine_experts(
        self,
        *,
        experts: dict[str, dict],
        weights: dict[str, float],
        regime: MarketRegime,
        conflict_count: int,
        event_strength: float,
    ) -> dict:
        ordered = [(name, experts[name], float(weights.get(name, 0.0))) for name in experts]
        total_weight = sum(weight for _, _, weight in ordered) or 1.0

        up_prob = sum(expert["p_up"] * weight for _, expert, weight in ordered) / total_weight
        down_prob = sum(expert["p_down"] * weight for _, expert, weight in ordered) / total_weight
        expected_move = sum(expert["expected_move_pct"] * weight for _, expert, weight in ordered) / total_weight
        mean_confidence = sum(expert["confidence"] * weight for _, expert, weight in ordered) / total_weight

        signed_convictions = [
            ((expert["p_up"] - expert["p_down"]) * expert["confidence"], weight)
            for _, expert, weight in ordered
        ]
        if len(signed_convictions) > 1:
            mean_signed = sum(value * weight for value, weight in signed_convictions) / total_weight
            weighted_var = sum(
                weight * (value - mean_signed) ** 2
                for value, weight in signed_convictions
            ) / total_weight
            disagreement = weighted_var ** 0.5
        else:
            disagreement = 0.0
        disagreement_penalty = min(0.35, disagreement * 0.75)
        conflict_penalty = 0.08 * conflict_count
        direction_strength = max(up_prob, down_prob)
        raw_confidence = (mean_confidence * 0.65 + direction_strength * 0.35) * (1.0 - disagreement_penalty)
        raw_confidence *= (1.0 - min(0.20, conflict_penalty))
        raw_confidence += max(0.0, event_strength - 0.35) * 0.12
        raw_confidence *= _REGIME_CONFIDENCE_MULT.get(regime, 1.0)
        raw_confidence = self._clamp(raw_confidence, 0.10, 0.95)

        neutral_prob = min(
            0.45,
            max(0.0, (1.0 - direction_strength) * 0.55 + disagreement * 0.15),
        )
        total = up_prob + down_prob + neutral_prob
        if total <= 0:
            total = 1.0

        return {
            "up_prob": up_prob / total,
            "down_prob": down_prob / total,
            "neutral_prob": neutral_prob / total,
            "raw_confidence": raw_confidence,
            "expected_move_pct": expected_move,
        }

    def _build_ml_features(
        self,
        *,
        symbol: str,
        asset_class: AssetClass,
        regime: MarketRegime,
        dominant_event: MappedEvent,
        aggregate: dict,
        ta_features: dict,
        base_rate: Optional[BaseRate],
        model_confidence: float,
    ) -> dict[str, float]:
        return FEATURE_ENG.build(
            symbol=symbol,
            asset_class=asset_class,
            ta_features=ta_features,
            sentiment=aggregate["net_sentiment"],
            news_sentiment=aggregate["net_sentiment"] if dominant_event.source_tier != SourceTier.TIER_3 else 0.0,
            reddit_sentiment=aggregate["net_sentiment"] if dominant_event.source_tier == SourceTier.TIER_3 else 0.0,
            source_count=len(aggregate["event_types_seen"]),
            event_type=dominant_event.event_type.value,
            magnitude=aggregate["max_magnitude"],
            novelty=aggregate["avg_novelty"],
            source_tier=aggregate["avg_source_tier"],
            regime=regime,
            base_rate=float(base_rate.up_frequency) if base_rate else 0.5,
            event_win_rate=float(base_rate.up_frequency) if base_rate else 0.5,
            accuracy_score=min(1.0, (float(base_rate.sample_count) / 100.0)) if base_rate else 0.5,
            model_confidence=model_confidence,
        )

    @staticmethod
    def _load_ta_features(symbol: str) -> dict:
        df = PRICE_HISTORY.get_cached(symbol, days=260)
        if df is None:
            return {}
        return TA.compute(df)

    @staticmethod
    def _build_driver_labels(
        *,
        event_drivers: list[str],
        flow_context: dict,
        graph_context: dict,
        foundation_context: dict,
        route_reason: str,
        ml_prediction: dict,
    ) -> list[str]:
        labels = list(event_drivers)
        imbalance = float(flow_context.get("imbalance", 0.0))
        if abs(imbalance) >= 0.20:
            labels.append(
                f"Order flow {flow_context.get('pressure', 'balanced')} ({imbalance:+.2f})"
            )
        graph_score = float(graph_context.get("confirmation_score", 0.5))
        if graph_score >= 0.60:
            labels.append(
                f"Graph propagation confirmed by {graph_context.get('sector_strength', 'peer graph')}"
            )
        foundation_move = float(foundation_context.get("expected_move_pct", 0.0))
        if abs(foundation_move) >= 0.50:
            labels.append(
                f"Temporal forecaster sees {foundation_move:+.2f}% path"
            )
        drivers = ml_prediction.get("feature_drivers") or []
        if drivers:
            labels.append(f"ML driver: {drivers[0][0]}")
        if route_reason:
            labels.append(f"Router: {route_reason}")

        deduped: list[str] = []
        seen: set[str] = set()
        for label in labels:
            if label in seen:
                continue
            seen.add(label)
            deduped.append(label)
            if len(deduped) >= 5:
                break
        return deduped

    @staticmethod
    def _derive_modalities(events: list[MappedEvent]) -> list[str]:
        tags: list[str] = []

        def add(tag: str) -> None:
            if tag not in tags:
                tags.append(tag)

        for ev in events:
            source = ev.raw_event.source.lower()
            if ev.event_type.value == "visual_pattern" or source == "chart_agent":
                add("Vision-backed")
            elif ev.event_type.value == "price_action" or source == "price_action":
                add("Momentum")
            elif source in {"finnhub", "newsapi", "gdelt"}:
                add("News-backed")
            elif source in {"reddit", "google_trends"}:
                add("Attention-backed")
            elif source == "graph_propagation":
                add("Graph-backed")

        if not tags:
            add("Quant-backed")
        return tags[:3]

    def detect_regime(
        self,
        price_changes: list[float],
    ) -> MarketRegime:
        if len(price_changes) < 5:
            return MarketRegime.CALM

        std = statistics.stdev(price_changes)
        signs = [1 if x > 0 else -1 for x in price_changes]
        same_dir = sum(1 for i in range(1, len(signs)) if signs[i] == signs[i - 1])
        auto_corr = same_dir / (len(signs) - 1)

        if std > 2.5:
            return MarketRegime.CHAOTIC if std > 4.0 else MarketRegime.VOLATILE
        if auto_corr > 0.65:
            return MarketRegime.MOMENTUM
        if auto_corr < 0.35:
            return MarketRegime.MEAN_REVERT
        return MarketRegime.CALM

    @staticmethod
    def _source_tier_value(source_tier: SourceTier) -> float:
        return {
            SourceTier.TIER_1: 1.0,
            SourceTier.TIER_2: 0.5,
            SourceTier.TIER_3: 0.0,
        }.get(source_tier, 0.5)

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, float(value)))


PREDICTION_ENGINE = PredictionEngine()
