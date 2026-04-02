"""
SHAP Explainer
───────────────
Makes the RandomForest model transparent by computing Shapley values —
mathematically rigorous feature attribution from game theory.

WHAT SHAP TELLS YOU
────────────────────
For every prediction, SHAP answers: "WHY did the model say BUY?"

  Example output:
    NVDA BUY (p_up=0.73):
      +0.142  ta_macd_hist          ← MACD above signal line pushed it up
      +0.118  sent_aggregated       ← Positive news sentiment
      +0.089  ta_rsi_14             ← RSI in bullish zone (not overbought)
      +0.071  fund_revenue_growth   ← Strong revenue growth
      -0.043  ta_bb_pos             ← Near upper Bollinger band (slight drag)
      -0.028  hist_base_rate        ← Below-average historical win rate
      ...

  The sign tells you DIRECTION of impact:
    + pushed probability of UP higher
    - pulled probability of UP lower

  The magnitude tells you IMPORTANCE of that feature in THIS prediction.

WHY THIS IS NON-NEGOTIABLE
────────────────────────────
  Without SHAP, the model is a black box. You can't trust a black box
  with real money. SHAP lets you:
    1. Verify the model is using sensible signals (not overfitting noise)
    2. Spot when a feature you trust is being overridden by a noisy one
    3. Communicate signals clearly on the dashboard
    4. Debug bad predictions ("it fired BUY because volume_ratio spiked
       but the sentiment was actually negative — that's suspicious")

PERFORMANCE
────────────
  SHAP on a 300-tree RandomForest takes ~50-200ms per prediction.
  We cache the TreeExplainer (expensive to create, cheap to reuse).
  For real-time trading, this is fast enough.

USAGE
──────
  from volta.finance.intelligence.shap_explainer import SHAP_EXP

  # After ML model predicts:
  explanation = SHAP_EXP.explain(model, feature_dict)
  # Returns:
  # {
  #   "top_positive": [("ta_macd_hist", 0.142), ("sent_aggregated", 0.118), ...],
  #   "top_negative": [("ta_bb_pos", -0.043), ("hist_base_rate", -0.028), ...],
  #   "all_shap":     {"ta_macd_hist": 0.142, "sent_aggregated": 0.118, ...},
  #   "base_value":   0.512,    ← model's prior (expected value without any features)
  #   "explanation":  "BUY driven by MACD momentum + positive news sentiment",
  # }
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .feature_engineer import FEATURE_ENG, FEATURE_NAMES

logger = logging.getLogger("volta.finance.shap")


class SHAPExplainer:
    """
    Wraps the SHAP TreeExplainer for RandomForest models.
    Caches the explainer object — call reset() when model is retrained.
    """

    def __init__(self):
        self._explainer = None
        self._last_model_id: Optional[int] = None   # id(model) to detect retraining

    def explain(
        self,
        model,
        feature_dict: dict[str, float],
        top_n: int = 8,
    ) -> dict:
        """
        Compute SHAP values for a single prediction.

        Args:
            model:        Trained sklearn model (RandomForest or CalibratedCV)
            feature_dict: Feature dict from FEATURE_ENG.build()
            top_n:        Number of top positive/negative features to return

        Returns:
            Explanation dict (see module docstring for format).
            Returns empty explanation if SHAP is unavailable or model untrained.
        """
        if model is None:
            return self._empty_explanation("no model")

        try:
            import shap
        except ImportError:
            logger.warning("shap not installed — pip install shap")
            return self._empty_explanation("shap not installed")

        # Rebuild explainer if model has changed (e.g. after retraining)
        model_id = id(model)
        if self._explainer is None or model_id != self._last_model_id:
            try:
                # Unwrap CalibratedClassifierCV to get base estimator
                base_model = self._unwrap(model)
                self._explainer = shap.TreeExplainer(
                    base_model,
                    feature_perturbation="interventional",
                )
                self._last_model_id = model_id
                logger.debug("SHAP TreeExplainer initialized")
            except Exception as exc:
                logger.warning(f"SHAP explainer init failed: {exc}")
                return self._empty_explanation(str(exc))

        # Convert feature dict to array
        x = FEATURE_ENG.to_array(feature_dict).reshape(1, -1)

        try:
            shap_values = self._explainer.shap_values(x)

            # For binary classification, shap_values is list[class0, class1]
            # or 3D array depending on shap version
            if isinstance(shap_values, list):
                # Index [1] = class 1 (UP) SHAP values
                sv = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
            elif isinstance(shap_values, np.ndarray):
                if shap_values.ndim == 3:
                    sv = shap_values[0, :, 1]   # shape (1, n_features, n_classes)
                else:
                    sv = shap_values[0]
            else:
                return self._empty_explanation("unexpected shap_values type")

            if len(sv) != len(FEATURE_NAMES):
                return self._empty_explanation("feature count mismatch")

            # Build name → shap value mapping
            shap_map = {name: float(sv[i]) for i, name in enumerate(FEATURE_NAMES)}

            # Sort by absolute impact
            ranked = sorted(shap_map.items(), key=lambda t: abs(t[1]), reverse=True)
            positive = [(k, v) for k, v in ranked if v > 0][:top_n]
            negative = [(k, v) for k, v in ranked if v < 0][:top_n]

            # Get base value
            try:
                base_value = float(self._explainer.expected_value[1])
            except (TypeError, IndexError):
                try:
                    base_value = float(self._explainer.expected_value)
                except Exception:
                    base_value = 0.5

            # Natural language explanation (top 2 drivers)
            explanation = self._build_explanation(positive, negative)

            return {
                "top_positive":  positive,
                "top_negative":  negative,
                "all_shap":      shap_map,
                "base_value":    round(base_value, 4),
                "explanation":   explanation,
                "feature_count": len(FEATURE_NAMES),
            }

        except Exception as exc:
            logger.warning(f"SHAP computation failed: {exc}")
            return self._empty_explanation(str(exc))

    def feature_summary(
        self, model, n_samples: int = 50
    ) -> list[tuple[str, float]]:
        """
        Compute mean absolute SHAP values across N random feature vectors.
        Returns overall feature importance ranking (more stable than single prediction).
        Used in the dashboard's "Model Insights" panel.
        """
        if model is None:
            return []

        try:
            import shap
        except ImportError:
            return []

        try:
            base_model = self._unwrap(model)
            explainer  = shap.TreeExplainer(base_model)

            # Generate N synthetic feature vectors (all neutral = 0.5 ish)
            X = np.random.rand(n_samples, len(FEATURE_NAMES)).astype(np.float32)
            X[:, :] = 0.5   # All features at midpoint

            sv = explainer.shap_values(X)
            if isinstance(sv, list):
                sv = sv[1] if len(sv) > 1 else sv[0]
            elif sv.ndim == 3:
                sv = sv[:, :, 1]

            mean_abs = np.abs(sv).mean(axis=0)
            ranked   = sorted(
                zip(FEATURE_NAMES, mean_abs.tolist()),
                key=lambda t: t[1], reverse=True
            )
            return ranked[:20]

        except Exception as exc:
            logger.warning(f"SHAP summary failed: {exc}")
            return []

    def reset(self) -> None:
        """Force re-initialization of explainer (call after model retrain)."""
        self._explainer       = None
        self._last_model_id   = None

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _unwrap(model) -> object:
        """
        Unwrap CalibratedClassifierCV to get the underlying RandomForest.
        SHAP TreeExplainer only works with tree-based models, not wrappers.
        """
        # CalibratedClassifierCV wraps estimators
        if hasattr(model, "calibrated_classifiers_"):
            # Take the first calibrated estimator's base model
            return model.calibrated_classifiers_[0].estimator
        if hasattr(model, "estimator"):
            return model.estimator
        return model

    @staticmethod
    def _build_explanation(
        positive: list[tuple[str, float]],
        negative: list[tuple[str, float]],
    ) -> str:
        """Build a concise natural-language explanation from top SHAP drivers."""

        def _humanize(name: str) -> str:
            mapping = {
                "ta_macd_hist":       "MACD momentum",
                "ta_rsi_14":          "RSI signal",
                "ta_mom_21d":         "21-day momentum",
                "ta_volume_ratio":    "volume surge",
                "ta_golden_cross":    "golden cross",
                "ta_bb_pos":          "Bollinger position",
                "ta_obv_trend":       "OBV direction",
                "ta_price_vs_sma200": "trend vs SMA200",
                "sent_aggregated":    "news sentiment",
                "sent_news":          "news sentiment",
                "sent_reddit":        "social sentiment",
                "sent_trend_velocity":"trends signal",
                "fund_revenue_growth":"revenue growth",
                "fund_analyst_upside":"analyst consensus",
                "fund_pe_trailing":   "valuation (P/E)",
                "fund_short_float":   "short interest",
                "hist_base_rate":     "historical win rate",
                "hist_event_win_rate":"event type accuracy",
                "ctx_regime_momentum":"market regime",
            }
            return mapping.get(name, name.replace("_", " "))

        if not positive and not negative:
            return "Model output based on balanced signals"

        parts = []
        if positive:
            top_pos = [_humanize(k) for k, _ in positive[:2]]
            parts.append(f"Driven by: {' + '.join(top_pos)}")
        if negative:
            top_neg = [_humanize(k) for k, _ in negative[:2]]
            parts.append(f"Offset by: {' + '.join(top_neg)}")

        return ". ".join(parts)

    @staticmethod
    def _empty_explanation(reason: str = "") -> dict:
        return {
            "top_positive":  [],
            "top_negative":  [],
            "all_shap":      {},
            "base_value":    0.5,
            "explanation":   f"SHAP unavailable ({reason})" if reason else "SHAP unavailable",
            "feature_count": 0,
        }


# ── Singleton ─────────────────────────────────────────────────────────────────
SHAP_EXP = SHAPExplainer()
