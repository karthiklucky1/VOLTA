"""
Technical Analysis Engine
──────────────────────────
Computes 25+ indicators from OHLCV price history.

INDICATORS COMPUTED
────────────────────
Trend:
  SMA_20, SMA_50, SMA_200          Simple Moving Averages
  EMA_9, EMA_21                    Exponential Moving Averages
  price_vs_sma200                  Above/below 200-day MA (trend regime)
  golden_cross                     EMA9 > SMA50 (bullish structure)

Momentum:
  RSI_14, RSI_2                    Relative Strength Index (14-day & short-term)
  MACD_line, MACD_signal, MACD_hist MACD crossover system
  stoch_k, stoch_d                 Stochastic oscillator
  williams_r                       Williams %R (-100 to 0)
  mom_1d, mom_5d, mom_21d          Price momentum (1, 5, 21-day returns)

Volatility:
  ATR_14                           Average True Range (raw volatility)
  atr_pct                          ATR as % of price (normalized)
  bb_upper, bb_lower, bb_pos       Bollinger Band position (0=lower, 1=upper)
  volatility_21d                   21-day rolling std of daily returns

Volume:
  volume_ratio                     Current volume vs 20-day average
  obv_trend                        On-Balance Volume direction
  vwap_gap                         Distance from VWAP (intraday proxy)

OUTPUT
──────
Returns a dict with all indicator values normalized where possible.
NaN values are filled with 0 (safe default for ML feature vector).

USAGE
─────
  from volta.finance.intelligence.technical_analysis import TA

  df   = PRICE_HISTORY.get("AAPL", days=252)
  feats = TA.compute(df)
  # {"RSI_14": 58.3, "MACD_hist": 0.23, "bb_pos": 0.71, ...}
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("volta.finance.ta")


class TechnicalAnalysis:
    """
    Computes all technical indicators from an OHLCV DataFrame.
    Stateless — call compute(df) repeatedly as new data arrives.
    """

    def compute(self, df: pd.DataFrame) -> dict[str, float]:
        """
        Takes an OHLCV DataFrame with columns: open, high, low, close, volume.
        Returns a flat dict of feature_name → float value.
        All values are finite (NaN/inf replaced with 0).
        """
        if df is None or len(df) < 10:
            return {}

        close  = df["close"].astype(float)
        high   = df["high"].astype(float)   if "high"   in df.columns else close
        low    = df["low"].astype(float)    if "low"    in df.columns else close
        volume = df["volume"].astype(float) if "volume" in df.columns else pd.Series(
            np.ones(len(close)), index=close.index
        )

        feats: dict[str, float] = {}

        # ── Trend indicators ──────────────────────────────────────────────────
        feats.update(self._trend(close))

        # ── Momentum indicators ───────────────────────────────────────────────
        feats.update(self._momentum(close, high, low))

        # ── Volatility indicators ─────────────────────────────────────────────
        feats.update(self._volatility(close, high, low))

        # ── Volume indicators ─────────────────────────────────────────────────
        feats.update(self._volume(close, high, low, volume))

        # ── Clean: replace NaN/inf with 0 ────────────────────────────────────
        return {k: float(v) if np.isfinite(float(v)) else 0.0
                for k, v in feats.items()}

    # ── Trend ─────────────────────────────────────────────────────────────────

    def _trend(self, close: pd.Series) -> dict:
        feats = {}
        price = float(close.iloc[-1])

        # Simple Moving Averages
        for n in [20, 50, 200]:
            if len(close) >= n:
                ma = float(close.rolling(n).mean().iloc[-1])
                feats[f"sma_{n}"] = ma
                feats[f"price_vs_sma{n}"] = (price - ma) / ma if ma > 0 else 0.0
            else:
                feats[f"sma_{n}"] = price
                feats[f"price_vs_sma{n}"] = 0.0

        # Exponential Moving Averages
        for n in [9, 21]:
            if len(close) >= n:
                ema = float(close.ewm(span=n, adjust=False).mean().iloc[-1])
                feats[f"ema_{n}"] = ema
                feats[f"price_vs_ema{n}"] = (price - ema) / ema if ema > 0 else 0.0
            else:
                feats[f"ema_{n}"] = price
                feats[f"price_vs_ema{n}"] = 0.0

        # Golden cross: EMA9 > SMA50 (bullish) vs death cross
        if "ema_9" in feats and "sma_50" in feats:
            feats["golden_cross"] = 1.0 if feats["ema_9"] > feats["sma_50"] else -1.0

        # Price position relative to 52-week high/low
        if len(close) >= 252:
            hi_52w = float(close.rolling(252).max().iloc[-1])
            lo_52w = float(close.rolling(252).min().iloc[-1])
            rng    = hi_52w - lo_52w
            feats["pct_from_52w_high"] = (price - hi_52w) / hi_52w if hi_52w > 0 else 0.0
            feats["position_52w"]      = (price - lo_52w) / rng if rng > 0 else 0.5

        return feats

    # ── Momentum ──────────────────────────────────────────────────────────────

    def _momentum(self, close: pd.Series, high: pd.Series, low: pd.Series) -> dict:
        feats = {}
        returns = close.pct_change()

        # Price momentum (returns over different windows)
        for n, label in [(1, "mom_1d"), (5, "mom_5d"), (21, "mom_21d")]:
            if len(close) > n:
                feats[label] = float(close.pct_change(n).iloc[-1])
            else:
                feats[label] = 0.0

        # RSI
        if len(close) >= 15:
            feats["rsi_14"] = self._rsi(close, 14)
            feats["rsi_overbought"] = 1.0 if feats["rsi_14"] > 70 else 0.0
            feats["rsi_oversold"]   = 1.0 if feats["rsi_14"] < 30 else 0.0
        if len(close) >= 5:
            feats["rsi_2"] = self._rsi(close, 2)

        # MACD (12, 26, 9)
        if len(close) >= 35:
            ema12 = close.ewm(span=12, adjust=False).mean()
            ema26 = close.ewm(span=26, adjust=False).mean()
            macd_line   = ema12 - ema26
            macd_signal = macd_line.ewm(span=9, adjust=False).mean()
            macd_hist   = macd_line - macd_signal
            price       = float(close.iloc[-1])

            feats["macd_line"]    = float(macd_line.iloc[-1]) / price if price > 0 else 0.0
            feats["macd_signal"]  = float(macd_signal.iloc[-1]) / price if price > 0 else 0.0
            feats["macd_hist"]    = float(macd_hist.iloc[-1]) / price if price > 0 else 0.0
            feats["macd_bullish"] = 1.0 if feats["macd_hist"] > 0 else 0.0

            # MACD crossover in last 3 bars
            hist_series = macd_hist.tail(3).values
            if len(hist_series) >= 2:
                feats["macd_cross_up"]   = 1.0 if hist_series[-2] < 0 < hist_series[-1] else 0.0
                feats["macd_cross_down"] = 1.0 if hist_series[-2] > 0 > hist_series[-1] else 0.0

        # Stochastic (14, 3)
        if len(close) >= 17:
            feats.update(self._stochastic(high, low, close, k=14, d=3))

        # Williams %R
        if len(close) >= 14:
            feats["williams_r"] = self._williams_r(high, low, close, period=14)

        return feats

    # ── Volatility ────────────────────────────────────────────────────────────

    def _volatility(self, close: pd.Series, high: pd.Series, low: pd.Series) -> dict:
        feats = {}
        price = float(close.iloc[-1])

        # ATR (Average True Range)
        if len(close) >= 15:
            atr = self._atr(high, low, close, period=14)
            feats["atr_14"]    = atr
            feats["atr_pct"]   = atr / price if price > 0 else 0.0

        # Bollinger Bands (20, 2)
        if len(close) >= 20:
            bb_mid   = close.rolling(20).mean()
            bb_std   = close.rolling(20).std()
            bb_upper = bb_mid + 2 * bb_std
            bb_lower = bb_mid - 2 * bb_std

            bbu = float(bb_upper.iloc[-1])
            bbl = float(bb_lower.iloc[-1])
            bb_range = bbu - bbl

            feats["bb_upper"] = bbu
            feats["bb_lower"] = bbl
            feats["bb_pos"]   = (price - bbl) / bb_range if bb_range > 0 else 0.5
            feats["bb_squeeze"] = 1.0 if (float(bb_std.iloc[-1]) < float(bb_std.rolling(20).mean().iloc[-1])) else 0.0

        # Historical volatility (21-day)
        if len(close) >= 22:
            log_ret = np.log(close / close.shift(1)).dropna()
            feats["volatility_21d"] = float(log_ret.tail(21).std() * np.sqrt(252))

        # Recent high/low range
        if len(close) >= 5:
            recent_hi = float(close.tail(5).max())
            recent_lo = float(close.tail(5).min())
            feats["range_5d_pct"] = (recent_hi - recent_lo) / recent_lo if recent_lo > 0 else 0.0

        return feats

    # ── Volume ────────────────────────────────────────────────────────────────

    def _volume(
        self, close: pd.Series, high: pd.Series, low: pd.Series, volume: pd.Series
    ) -> dict:
        feats = {}

        if volume.sum() == 0:
            return feats

        # Volume ratio vs 20-day average
        if len(volume) >= 20:
            vol_20avg = float(volume.rolling(20).mean().iloc[-1])
            feats["volume_ratio"] = float(volume.iloc[-1]) / vol_20avg if vol_20avg > 0 else 1.0
            feats["volume_spike"] = 1.0 if feats["volume_ratio"] > 2.0 else 0.0

        # On-Balance Volume (OBV) trend
        if len(close) >= 10:
            obv = (volume * np.sign(close.diff())).fillna(0).cumsum()
            obv_ema = obv.ewm(span=10, adjust=False).mean()
            feats["obv_trend"] = 1.0 if float(obv.iloc[-1]) > float(obv_ema.iloc[-1]) else -1.0

        # Price-Volume divergence (price up, volume down = weak move)
        if len(close) >= 5:
            price_dir  = 1.0 if float(close.pct_change(5).iloc[-1]) > 0 else -1.0
            vol_dir    = 1.0 if float(volume.pct_change(5).iloc[-1]) > 0 else -1.0
            feats["pv_confirm"] = 1.0 if price_dir == vol_dir else -1.0   # +1 = confirmed

        # Accumulation/Distribution (Chaikin)
        if len(close) >= 5:
            mf_mult  = ((close - low) - (high - close)) / (high - low + 1e-9)
            mf_vol   = mf_mult * volume
            feats["ad_ratio"] = float(mf_vol.tail(5).sum() / (volume.tail(5).sum() + 1e-9))

        return feats

    # ── Indicator helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> float:
        delta = close.diff()
        gain  = delta.clip(lower=0)
        loss  = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
        rs   = avg_gain / (avg_loss + 1e-9)
        rsi  = 100 - (100 / (1 + rs))
        return float(rsi.iloc[-1])

    @staticmethod
    def _stochastic(high, low, close, k=14, d=3) -> dict:
        lowest_low   = low.rolling(k).min()
        highest_high = high.rolling(k).max()
        stoch_k = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-9)
        stoch_d = stoch_k.rolling(d).mean()
        return {
            "stoch_k": float(stoch_k.iloc[-1]),
            "stoch_d": float(stoch_d.iloc[-1]),
            "stoch_overbought": 1.0 if float(stoch_k.iloc[-1]) > 80 else 0.0,
            "stoch_oversold":   1.0 if float(stoch_k.iloc[-1]) < 20 else 0.0,
        }

    @staticmethod
    def _williams_r(high, low, close, period=14) -> float:
        hi = high.rolling(period).max()
        lo = low.rolling(period).min()
        wr = -100 * (hi - close) / (hi - lo + 1e-9)
        return float(wr.iloc[-1])

    @staticmethod
    def _atr(high, low, close, period=14) -> float:
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low  - close.shift()).abs(),
        ], axis=1).max(axis=1)
        return float(tr.ewm(span=period, adjust=False).mean().iloc[-1])

    def get_summary(self, feats: dict) -> dict:
        """
        Returns a human-readable signal summary from computed features.
        Used in the dashboard 'Technical' panel.
        """
        rsi   = feats.get("rsi_14", 50)
        macd  = feats.get("macd_hist", 0)
        bb    = feats.get("bb_pos", 0.5)
        vol   = feats.get("volume_ratio", 1.0)
        trend = feats.get("price_vs_sma200", 0)
        mom   = feats.get("mom_21d", 0)

        # Overall TA score (-1 to +1)
        ta_score = (
            self._score_rsi(rsi)      * 0.25 +
            (1.0 if macd > 0 else -1.0) * 0.20 +
            self._score_bb(bb)        * 0.15 +
            (1.0 if vol > 1.2 else 0.0) * 0.10 +
            (1.0 if trend > 0 else -1.0) * 0.20 +
            (1.0 if mom > 0 else -1.0) * 0.10
        )

        signals = []
        if rsi > 70:  signals.append("RSI overbought")
        if rsi < 30:  signals.append("RSI oversold")
        if macd > 0:  signals.append("MACD bullish")
        if macd < 0:  signals.append("MACD bearish")
        if bb > 0.9:  signals.append("BB upper band")
        if bb < 0.1:  signals.append("BB lower band")
        if trend > 0: signals.append("Above SMA200")
        if vol > 2.0: signals.append("Volume spike")

        return {
            "ta_score":  round(ta_score, 3),
            "signals":   signals,
            "rsi":       round(rsi, 1),
            "macd_bias": "bullish" if macd > 0 else "bearish",
            "trend":     "uptrend" if trend > 0 else "downtrend",
            "bb_pos":    round(bb, 3),
            "volume":    f"{vol:.1f}x avg",
        }

    @staticmethod
    def _score_rsi(rsi: float) -> float:
        if rsi < 20: return +1.0   # deeply oversold → contrarian buy
        if rsi < 30: return +0.5
        if rsi < 50: return 0.0
        if rsi < 70: return +0.3   # in bullish momentum zone
        return -0.5                # overbought

    @staticmethod
    def _score_bb(bb_pos: float) -> float:
        if bb_pos < 0.1: return +1.0   # near lower band → oversold
        if bb_pos > 0.9: return -1.0   # near upper band → overbought
        if bb_pos > 0.5: return +0.3   # above mid
        return -0.3


# ── Singleton ─────────────────────────────────────────────────────────────────
TA = TechnicalAnalysis()
