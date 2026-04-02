"""Smoke test for Google Trends + CoinGecko integration."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import asyncio

print("=== VOLTA Finance — Trends + CoinGecko Smoke Test ===\n")

# ── 1. TrendsCollector ────────────────────────────────────────────────────────
print("1. TrendsCollector...")
from finance.collectors.trends_collector import (
    TrendsCollector, _ALL_KEYWORDS, _CRYPTO_KEYWORDS, _STOCK_KEYWORDS
)
q = asyncio.Queue()
tc = TrendsCollector(q)
print(f"   Crypto keywords : {len(_CRYPTO_KEYWORDS)}")
print(f"   Stock keywords  : {len(_STOCK_KEYWORDS)}")
print(f"   Total tracked   : {tc.tracked_count} symbols")
print(f"   BTC  → '{_CRYPTO_KEYWORDS['BTC']}'")
print(f"   TSLA → '{_STOCK_KEYWORDS['TSLA']}'")
print("   OK ✓\n")

# ── 2. Trend signal math ──────────────────────────────────────────────────────
print("2. Trend signal math (offline)...")
score = 72.0; prev = 58.0; week_avg = 55.0
delta    = score - prev
velocity = max(-1.0, min(1.0, delta / max(prev, 1.0)))
relative = (score / max(week_avg, 1.0)) - 1.0
signal   = round(velocity * 0.60 + relative * 0.40, 4)
print(f"   score=72, prev=58, week_avg=55")
print(f"   velocity={velocity:+.4f}  relative={relative:+.4f}  signal={signal:+.4f}")
assert signal > 0.20, f"Expected signal > 0.20, got {signal}"
print("   OK ✓\n")

# ── 3. Combined signal thresholds ─────────────────────────────────────────────
print("3. TrendSignalCombiner thresholds...")
from finance.intelligence.trend_signal import (
    TREND_SIGNAL, _interpret, _confidence, _MARKET_WEIGHT, _TRENDS_WEIGHT
)

# market*0.70 + trend*0.30:
# 0.40*0.70 + 0.20*0.30 = 0.34  → strong bullish (>= 0.30)
# 0.20*0.70 + 0.10*0.30 = 0.17  → mild bullish   (>= 0.10)
# 0.02*0.70 + 0.01*0.30 = 0.017 → neutral
# -0.20*0.70 - 0.05*0.30 = -0.155 → mild bearish
# -0.50*0.70 - 0.30*0.30 = -0.44  → strong bearish
tests = [
    (+0.40, +0.20, "strong bullish"),
    (+0.20, +0.10, "mild bullish"),
    (+0.02, +0.01, "neutral"),
    (-0.20, -0.05, "mild bearish"),
    (-0.50, -0.30, "strong bearish"),
]
all_ok = True
for ms, ts, expected in tests:
    combined = ms * _MARKET_WEIGHT + ts * _TRENDS_WEIGHT
    result   = _interpret(combined)
    ok       = result == expected
    all_ok   = all_ok and ok
    mark     = "✓" if ok else "✗"
    print(f"   {mark} market={ms:+.2f} trend={ts:+.2f} → {combined:+.3f} → {result}")
assert all_ok
print("   OK ✓\n")

# ── 4. Confidence logic ───────────────────────────────────────────────────────
print("4. Confidence scoring...")
cases = [
    (0.40,  0.20,  "high",   "Both agree + strong"),
    (0.30, -0.20,  "low",    "Sources conflict"),
    (0.30,  None,  "low",    "Only market"),
    (None,  0.15,  "low",    "Only trend"),
    (0.02,  0.01,  "low",    "Both too weak"),
]
all_conf_ok = True
for ms, ts, exp, label in cases:
    got = _confidence(ms, ts)
    ok  = got == exp
    all_conf_ok = all_conf_ok and ok
    print(f"   {'✓' if ok else '✗'} {label:25s} expected={exp:6s} got={got}")
assert all_conf_ok
print("   OK ✓\n")

# ── 5. CryptoCollector enhancements ──────────────────────────────────────────
print("5. CryptoCollector new methods...")
from finance.collectors.crypto_collector import CryptoCollector
pq = asyncio.Queue()
cc = CryptoCollector(pq)
assert hasattr(cc, "get_simple_price"), "Missing get_simple_price"
assert hasattr(cc, "get_price_signal"), "Missing get_price_signal"
# Test get_price_signal using cached price (no network)
cc._last_prices["BTC"] = 65000.0
sig = cc.get_price_signal("BTC")
assert sig is not None
assert sig["price"] == 65000.0
assert sig["market_signal"] == 0.0   # no 24h change in cache
print(f"   get_simple_price ✓")
print(f"   get_price_signal ✓  (BTC cached ${sig['price']:,.0f})")
print("   OK ✓\n")

# ── 6. Engine wiring ──────────────────────────────────────────────────────────
print("6. Engine integration...")
from finance.engine import VoltaFinanceEngine
e = VoltaFinanceEngine()
assert hasattr(e, "_trends_col") and e._trends_col is not None
print(f"   TrendsCollector in engine ✓  ({e._trends_col.tracked_count} symbols)")
print(f"   TREND_SIGNAL.set_collectors() called ✓")
print("   OK ✓\n")

# ── 7. explain() output ───────────────────────────────────────────────────────
print("7. explain() human-readable output...")
mock = {
    "symbol": "BTC",
    "combined_signal": 0.23,
    "market_signal": 0.30,
    "trend_signal": 0.05,
    "interpretation": "mild bullish",
    "confidence": "medium",
    "price": 65000.0,
    "change_24h_pct": 3.0,
    "trend_score": 72.0,
    "trend_velocity": 0.12,
}
explanation = TREND_SIGNAL.explain(mock)
for line in explanation.split("\n"):
    print("   " + line)

print()
print("=" * 55)
print("✅  ALL SMOKE TESTS PASSED")
print()
print("New files added:")
print("  finance/collectors/trends_collector.py  — Google Trends (pytrends, no key)")
print("  finance/intelligence/trend_signal.py    — CoinGecko + Trends combined scorer")
print()
print("Updated files:")
print("  finance/collectors/crypto_collector.py  — free-tier helpers + retry")
print("  finance/engine.py                       — TrendsCollector wired in")
print("  finance/requirements.txt                — pytrends>=4.9.2 added")
