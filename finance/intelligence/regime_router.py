"""
Regime-Aware Expert Router
──────────────────────────
Provides a lightweight MoE-style gating layer for VOLTA's prediction experts.

The router does not replace the experts; it decides which experts deserve more
weight given the current market regime and the structure of the incoming event.
"""

from __future__ import annotations

from ..models import MarketRegime


class RegimeRouter:
    def route(
        self,
        *,
        regime: MarketRegime,
        horizon_hours: int,
        event_strength: float,
        has_price_action: bool,
        has_visual_pattern: bool,
        has_macro: bool,
        graph_score: float,
        flow_imbalance: float,
        conflict_count: int,
    ) -> dict:
        weights = {
            "bayes": 0.24,
            "ml": 0.19,
            "foundation": 0.23,
            "graph": 0.17,
            "flow": 0.17,
        }
        notes: list[str] = []

        if regime == MarketRegime.MOMENTUM:
            weights["ml"] += 0.05
            weights["foundation"] += 0.06
            weights["bayes"] -= 0.04
            weights["flow"] -= 0.03
            notes.append("momentum regime favored temporal experts")
        elif regime == MarketRegime.MEAN_REVERT:
            weights["bayes"] += 0.05
            weights["flow"] += 0.04
            weights["foundation"] -= 0.05
            notes.append("mean reversion increased short-horizon veto weight")
        elif regime == MarketRegime.VOLATILE:
            weights["flow"] += 0.08
            weights["graph"] += 0.04
            weights["foundation"] -= 0.07
            weights["ml"] -= 0.03
            notes.append("volatile regime shifted weight to flow and contagion")
        elif regime == MarketRegime.CHAOTIC:
            weights["flow"] += 0.10
            weights["graph"] += 0.06
            weights["foundation"] -= 0.09
            weights["ml"] -= 0.04
            weights["bayes"] -= 0.03
            notes.append("chaotic regime emphasized defensive experts")

        if horizon_hours <= 1:
            weights["flow"] += 0.10
            weights["graph"] += 0.05
            weights["foundation"] -= 0.08
            weights["bayes"] -= 0.04
            notes.append("1h horizon emphasized order flow")
        elif horizon_hours >= 168:
            weights["foundation"] += 0.10
            weights["ml"] += 0.04
            weights["flow"] -= 0.08
            weights["graph"] -= 0.02
            notes.append("long horizon emphasized distributional forecaster")

        if event_strength >= 0.55:
            weights["bayes"] += 0.10
            weights["flow"] += 0.04
            weights["foundation"] -= 0.09
            weights["ml"] -= 0.02
            notes.append("strong event evidence boosted event prior")

        if has_price_action:
            weights["flow"] += 0.05
            weights["ml"] += 0.03
            notes.append("price-action event boosted flow and ML")

        if has_visual_pattern:
            weights["ml"] += 0.05
            weights["foundation"] += 0.03
            weights["bayes"] -= 0.03
            notes.append("visual pattern boosted temporal experts")

        if has_macro:
            weights["bayes"] += 0.06
            weights["graph"] += 0.05
            weights["foundation"] -= 0.04
            notes.append("macro event boosted prior + propagation path")

        if graph_score >= 0.65:
            weights["graph"] += 0.08
            notes.append("sector confirmation increased graph weight")
        elif graph_score <= 0.35:
            weights["graph"] -= 0.05
            weights["bayes"] += 0.02
            notes.append("weak sector confirmation reduced graph weight")

        if abs(flow_imbalance) >= 0.45:
            weights["flow"] += 0.08
            notes.append("strong flow imbalance boosted microstructure expert")

        if conflict_count:
            weights["foundation"] += 0.03
            weights["bayes"] -= 0.02
            notes.append("conflicting evidence shifted weight to robust ensemble arms")

        clipped = {name: max(0.05, value) for name, value in weights.items()}
        total = sum(clipped.values()) or 1.0
        normalized = {name: round(value / total, 4) for name, value in clipped.items()}

        return {
            "weights": normalized,
            "reason": "; ".join(notes[:4]) if notes else "balanced router",
            "regime": regime.value,
        }


ROUTER = RegimeRouter()
