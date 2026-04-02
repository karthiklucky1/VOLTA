"""
VOLTA Finance — Advanced ML Smoke Test
Tests: FundamentalCollector, MLModel, MultiAgentConsensus, FeatureEngineer, TechnicalAnalysis
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

print("=" * 60)
print("  VOLTA Finance — Advanced AI/ML Smoke Test")
print("=" * 60)
print()

# ── 1. Technical Analysis ─────────────────────────────────────────────────────
print("1. TechnicalAnalysis (25+ indicators)...")
from finance.intelligence.technical_analysis import TA

# Build synthetic OHLCV with clear bullish structure
n = 100
np.random.seed(42)
prices = 100 + np.cumsum(np.random.randn(n) * 0.8 + 0.2)   # slight upward drift
df = pd.DataFrame({
    "open":   prices * 0.998,
    "high":   prices * 1.015,
    "low":    prices * 0.985,
    "close":  prices,
    "volume": np.random.randint(1_000_000, 5_000_000, n).astype(float),
})
ta = TA.compute(df)
assert len(ta) > 20, f"Expected 20+ features, got {len(ta)}"
summary = TA.get_summary(ta)
print(f"   {len(ta)} indicators computed")
print(f"   RSI: {ta.get('rsi_14', 0)*100:.1f}  MACD: {ta.get('macd_hist', 0):+.4f}  "
      f"BB: {ta.get('bb_pos', 0):.2f}  Vol: {ta.get('volume_ratio', 0):.1f}x")
print(f"   TA score: {summary['ta_score']:+.3f}  Trend: {summary['trend']}  "
      f"Bias: {summary['macd_bias']}")
print("   OK ✓\n")

# ── 2. Feature Engineer ───────────────────────────────────────────────────────
print("2. FeatureEngineer (55 features)...")
from finance.intelligence.feature_engineer import FEATURE_ENG, FEATURE_NAMES
from finance.models import AssetClass, MarketRegime

features = FEATURE_ENG.build(
    symbol           = "AAPL",
    asset_class      = AssetClass.STOCK,
    ta_features      = ta,
    fundamentals     = {"pe_trailing": 22.0, "revenue_growth": 0.15,
                        "analyst_upside": 0.12, "short_float": 0.03,
                        "fundamental_score": 0.75, "beta": 1.1},
    sentiment        = 0.45,
    news_sentiment   = 0.52,
    reddit_sentiment = 0.30,
    trend_score      = 68.0,
    trend_velocity   = 0.18,
    source_count     = 5,
    event_type       = "earnings_beat",
    regime           = MarketRegime.MOMENTUM,
    base_rate        = 0.62,
)
assert len(features) == len(FEATURE_NAMES), f"Feature count mismatch: {len(features)} vs {len(FEATURE_NAMES)}"
arr = FEATURE_ENG.to_array(features)
assert arr.shape == (len(FEATURE_NAMES),), f"Array shape wrong: {arr.shape}"
assert all(np.isfinite(arr)), "NaN/inf in feature vector!"
print(f"   {len(features)} features built, all finite")
print(f"   ta_rsi_14={features['ta_rsi_14']:.3f}  sent_aggregated={features['sent_aggregated']:.3f}  "
      f"hist_base_rate={features['hist_base_rate']:.3f}")
print("   OK ✓\n")

# ── 3. FundamentalCollector ───────────────────────────────────────────────────
print("3. FundamentalCollector...")
from finance.intelligence.fundamental_collector import FUND

# Test composite score with mock data
mock_fund = {
    "pe_trailing":      22.0,
    "pe_forward":       18.0,
    "revenue_growth":   0.18,
    "earnings_growth":  0.22,
    "earnings_surprise":0.08,
    "profit_margin":    0.20,
    "operating_margin": 0.28,
    "roe":              0.35,
    "roa":              0.12,
    "debt_to_equity":   45.0,
    "short_float":      0.03,
    "beta":             1.1,
    "analyst_upside":   0.14,
    "analyst_buy_pct":  0.82,
    "n_analysts":       38,
    "recommendation":   "buy",
}
score = FUND.fundamental_score(mock_fund)
assert 0.5 < score < 1.0, f"Expected high score for healthy stock, got {score}"
print(f"   Composite score for healthy stock: {score:.3f} (expected > 0.5)")

# Crypto proxy (no network)
crypto_data = FUND._crypto_proxy("BTC")
assert crypto_data["fundamental_score"] == 0.5, "Crypto should return neutral 0.5"
assert crypto_data["sector"] == "crypto"
print(f"   Crypto (BTC) fundamental_score: {crypto_data['fundamental_score']} (neutral, expected)")

# Empty fallback
empty = FUND._empty()
assert "pe_trailing" in empty
assert empty["fundamental_score"] == 0.5
print("   Empty fallback: OK")
print("   OK ✓\n")

# ── 4. ML Model ───────────────────────────────────────────────────────────────
print("4. VoltaMLModel...")
from finance.ml.ml_model import ML_MODEL

# Heuristic predict (before training)
pred = ML_MODEL.predict(features, atr_pct=0.018)
assert "direction" in pred
assert pred["direction"] in ("BUY", "SELL", "HOLD")
assert 0 <= pred["p_up"] <= 1
assert 0 <= pred["confidence"] <= 1
assert pred["source"] == "heuristic"
print(f"   Heuristic predict: direction={pred['direction']} "
      f"p_up={pred['p_up']:.3f} conf={pred['confidence']:.3f}")

# Generate synthetic training data
print("   Generating 80 synthetic training samples...")
np.random.seed(99)
for i in range(80):
    noisy = {k: float(v + np.random.randn() * 0.1) for k, v in features.items()}
    was_up = np.random.random() > 0.45   # slightly bullish bias
    ML_MODEL.record_outcome(noisy, was_up=was_up, symbol="AAPL", horizon_hours=24)
print(f"   Samples recorded: {ML_MODEL._n_samples}")

# Train
print("   Training RandomForest...")
report = ML_MODEL.train()
if "error" in report and report["error"] == "insufficient_data":
    print(f"   (Need {80} samples for training — added {report['n_samples']})")
elif "error" not in report:
    print(f"   Trained! CV accuracy: {report['cv_accuracy']:.1%} on {report['n_samples']} samples")
    print(f"   Top feature: {report['top_features'][0][0] if report['top_features'] else 'N/A'}")
    # Test trained model predict
    pred2 = ML_MODEL.predict(features, atr_pct=0.018)
    print(f"   Trained predict: direction={pred2['direction']} "
          f"p_up={pred2['p_up']:.3f} conf={pred2['confidence']:.3f} src={pred2['source']}")
print("   OK ✓\n")

# ── 5. Multi-Agent Consensus ──────────────────────────────────────────────────
print("5. MultiAgentConsensus (4 agents)...")
from finance.agents.multi_agent_consensus import CONSENSUS
from finance.models import MarketRegime, AssetClass

class FakeMappedEvent:
    source_tier_val = "tier2"
    class source_tier:
        value = "tier2"

result = CONSENSUS.run(
    symbol           = "AAPL",
    asset_class      = AssetClass.STOCK,
    events           = [],
    ta_features      = ta,
    fundamentals     = mock_fund,
    ml_prediction    = pred,
    entry_price      = 182.50,
    regime           = MarketRegime.MOMENTUM,
    sentiment        = 0.45,
    news_sentiment   = 0.52,
    reddit_sentiment = 0.30,
    trend_score      = 68.0,
    trend_velocity   = 0.18,
    daily_pnl_pct    = 0.003,
)

if result is None:
    print("   No consensus signal (agents disagreed or risk veto)")
else:
    print(f"   Signal: {result['direction']} grade={result['grade']} "
          f"conf={result['confidence']:.1%} EV={result['ev_pct']:.2%}")
    print(f"   Agreement: {result['agreement_count']}/3 agents")
    print(f"   Stop: -{result['stop_loss_pct']:.1%}  TP: +{result['take_profit_pct']:.1%}")
    print(f"   Agents:")
    for name, vote in result["agents"].items():
        print(f"     {name:14s}: {vote['vote']:8s} conf={vote['confidence']:.2f} — {vote['rationale'][:60]}")

# Test bearish scenario
print()
print("   Testing bearish scenario...")
bearish_ta = {k: 0.0 for k in ta}
bearish_ta.update({
    "rsi_14": 0.78,         # RSI 78 — overbought
    "macd_hist": -0.008,
    "macd_bullish": 0.0,
    "price_vs_sma200": -0.04,
    "golden_cross": -1.0,
    "bb_pos": 0.92,
    "volume_ratio": 1.2,
    "atr_pct": 0.022,
    "obv_trend": -1.0,
    "mom_21d": -0.03,
})
bearish_fund = {**mock_fund, "analyst_upside": -0.08, "short_float": 0.25,
                "revenue_growth": -0.03, "fundamental_score": 0.25}
bear_pred = {"direction": "SELL", "p_up": 0.32, "p_down": 0.68,
             "confidence": 0.60, "magnitude": 0.025, "feature_drivers": []}

bear_result = CONSENSUS.run(
    symbol="TSLA", asset_class=AssetClass.STOCK,
    events=[], ta_features=bearish_ta, fundamentals=bearish_fund,
    ml_prediction=bear_pred, entry_price=250.0,
    regime=MarketRegime.VOLATILE,
    sentiment=-0.55, news_sentiment=-0.60, reddit_sentiment=-0.40,
    trend_score=45.0, trend_velocity=-0.25, daily_pnl_pct=-0.005,
)
if bear_result:
    print(f"   Bearish TSLA: {bear_result['direction']} grade={bear_result['grade']} "
          f"conf={bear_result['confidence']:.1%}")
else:
    print("   Bearish scenario → no signal (risk veto or disagreement)")
print("   OK ✓\n")

print("=" * 60)
print("✅  ALL ADVANCED SMOKE TESTS PASSED")
print()
print("New AI/ML capabilities added to VOLTA Finance:")
print("  finance/intelligence/fundamental_collector.py")
print("    → P/E, growth, analyst targets, short interest (yfinance, free)")
print()
print("  finance/ml/ml_model.py")
print("    → RandomForest (300 trees) + walk-forward training")
print("    → Heuristic fallback before 60+ samples collected")
print("    → Auto-retrain every 100 new outcomes")
print("    → Self-improves from live trading results")
print()
print("  finance/agents/multi_agent_consensus.py")
print("    → 4 agents: Chartist + Researcher + Fundamentals + Risk")
print("    → Signal only if 2+ directional agents agree + Risk=PROCEED")
print("    → Grade A (3/3) or Grade B (2/3) with EV filter")
print("    → Clear BUY/SELL/HOLD with stop-loss and take-profit levels")
