"""
HMM Market Regime Detector
───────────────────────────
Uses a Hidden Markov Model to classify the current market into one of
four hidden states based on OBSERVABLE features from price action.

WHY HMM FOR REGIMES?
─────────────────────
Most systems hard-code regimes like "if VIX > 25 then VOLATILE" — but that's
a rule, not a model. HMMs are principled: they learn from data what the latent
(hidden) market state actually is, based on OBSERVABLE signals:

  Observables (what we see):
    - Daily return of SPY/BTC (market direction proxy)
    - 21-day realized volatility (annualized)
    - VIX-proxy: rolling std of returns
    - Volume ratio vs 20-day average

  Hidden states (what the model infers):
    - State 0: BULL MOMENTUM     → trending up, low volatility, high volume
    - State 1: BEAR / CORRECTION → trending down, rising volatility
    - State 2: SIDEWAYS          → low returns, compressed volatility
    - State 3: CRISIS / CHAOTIC  → extreme returns in either direction, vol spike

HOW IT WORKS
─────────────
  Gaussian HMM with 4 hidden states is trained on SPY (S&P 500) daily
  returns + volatility features. The model learns:
    - Transition matrix: P(state_t+1 | state_t)  — how regimes evolve
    - Emission means: what return/vol profile each regime produces
    - Initial state distribution

  At inference time, given the last 252 days of features, the Viterbi
  algorithm finds the most likely sequence of hidden states, and we take
  the LAST state as the current regime.

WHAT CHANGES BASED ON REGIME
──────────────────────────────
  The regime modifies behavior in two places:

  1. Risk Agent (multi_agent_consensus.py):
     - BULL: confidence multiplier 1.10, position size normal
     - SIDEWAYS: confidence multiplier 0.95, tighter TP (1.5x ATR not 2.5x)
     - BEAR: confidence multiplier 0.85, short-only signals preferred
     - CRISIS: confidence multiplier 0.70, trade size halved, stops tightened

  2. Prediction Engine:
     - Base rates adjusted by regime (bull markets have higher P(up))

SELF-IMPROVING
──────────────
  The HMM is retrained monthly from fresh yfinance SPY data.
  Transition matrix is saved to SQLite and reloaded on startup.

RETURNS
────────
  regime_hmm.detect() → MarketRegime enum (MOMENTUM | CALM | MEAN_REVERT | VOLATILE | CHAOTIC)
  regime_hmm.state_probs() → dict[str, float]  — probability of each state
  regime_hmm.explain() → str  — human-readable current regime description
"""

from __future__ import annotations

import datetime
import json
import logging
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np

from ..models import MarketRegime
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.regime_hmm")

# ── Constants ──────────────────────────────────────────────────────────────────
_N_STATES          = 4      # Hidden states in the HMM
_LOOKBACK_DAYS     = 252    # 1 year of daily features for training
_RETRAIN_DAYS      = 30     # Retrain HMM every 30 days
_INFERENCE_WINDOW  = 60     # Days of recent data for state inference

# Map HMM state index → MarketRegime
# (The HMM learns its own ordering; we assign labels post-hoc based on
# mean return and volatility of each state's emission distribution)
_STATE_LABELS = {
    0: MarketRegime.MOMENTUM,     # High return, low vol
    1: MarketRegime.MEAN_REVERT,  # Negative return, medium vol
    2: MarketRegime.CALM,         # Near-zero return, low vol
    3: MarketRegime.CHAOTIC,      # Extreme returns, high vol
}

_STATE_NAMES = {
    MarketRegime.MOMENTUM:    "BULL MOMENTUM",
    MarketRegime.MEAN_REVERT: "BEAR / CORRECTION",
    MarketRegime.CALM:        "SIDEWAYS / CALM",
    MarketRegime.CHAOTIC:     "CRISIS / VOLATILE",
    MarketRegime.VOLATILE:    "ELEVATED VOLATILITY",
}

_REGIME_CONFIDENCE_MULT = {
    MarketRegime.MOMENTUM:    1.10,
    MarketRegime.CALM:        1.00,
    MarketRegime.MEAN_REVERT: 0.90,
    MarketRegime.VOLATILE:    0.80,
    MarketRegime.CHAOTIC:     0.65,
}


class RegimeHMM:
    """
    Hidden Markov Model-based market regime detector.
    Trains on SPY (stock regime) and BTC-USD (crypto regime) separately.

    Usage:
        regime = REGIME_HMM.detect("SPY")  # returns MarketRegime
        probs  = REGIME_HMM.state_probs()
        note   = REGIME_HMM.explain()
    """

    def __init__(self):
        self._model_spy: Optional[object] = None   # hmmlearn GaussianHMM
        self._model_btc: Optional[object] = None
        self._state_map_spy: dict[int, MarketRegime] = dict(_STATE_LABELS)
        self._state_map_btc: dict[int, MarketRegime] = dict(_STATE_LABELS)

        self._current_regime_spy  = MarketRegime.CALM
        self._current_regime_btc  = MarketRegime.CALM
        self._current_probs_spy   = {r: 0.0 for r in MarketRegime}
        self._last_detection: Optional[datetime.datetime] = None
        self._last_retrain:   Optional[datetime.datetime] = None

        self._db_path = str(
            Path(FINANCE_CONFIG.db_path).parent / "regime_hmm.db"
        )
        try:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
        except OSError:
            import tempfile
            self._db_path = str(Path(tempfile.gettempdir()) / "volta_regime_hmm.db")
            self._init_db()

        # Try loading saved model
        self._try_load()

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, symbol: str = "SPY") -> MarketRegime:
        """
        Return the current market regime for a symbol.
        Automatically re-detects if last detection was > 1 hour ago.
        """
        is_crypto = self._is_crypto(symbol)
        cache_age = (
            datetime.datetime.utcnow() - self._last_detection
        ).total_seconds() / 3600 if self._last_detection else 999

        if cache_age > 1.0:
            self._run_detection()

        return self._current_regime_btc if is_crypto else self._current_regime_spy

    def state_probs(self, is_crypto: bool = False) -> dict[str, float]:
        """Return probability of each regime (most recent inference)."""
        return {
            r.value: self._current_probs_spy.get(r, 0.0)
            for r in MarketRegime
        }

    def confidence_multiplier(self, regime: MarketRegime) -> float:
        """Return the confidence adjustment factor for a given regime."""
        return _REGIME_CONFIDENCE_MULT.get(regime, 1.00)

    def explain(self, symbol: str = "SPY") -> str:
        """Return a human-readable description of the current regime."""
        regime = self.detect(symbol)
        name   = _STATE_NAMES.get(regime, regime.value)
        mult   = _REGIME_CONFIDENCE_MULT.get(regime, 1.0)
        prob   = self._current_probs_spy.get(regime, 0.0)

        advice = {
            MarketRegime.MOMENTUM:    "Trend-following signals favored. Normal position sizes.",
            MarketRegime.CALM:        "Range-bound market. Reduce position sizes slightly.",
            MarketRegime.MEAN_REVERT: "Counter-trend moves likely. Tighten stop-losses.",
            MarketRegime.VOLATILE:    "High volatility. Reduce size, widen stops.",
            MarketRegime.CHAOTIC:     "Crisis regime. Minimum position sizes. Avoid new longs.",
        }.get(regime, "")

        return (
            f"Regime: {name} (confidence {prob:.0%}) | "
            f"Signal multiplier: {mult:.2f} | {advice}"
        )

    def train(self, symbol: str = "SPY") -> dict:
        """
        Fit the HMM on historical data from yfinance.
        Returns training summary dict.
        """
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            return {"error": "hmmlearn not installed — pip install hmmlearn"}

        X, _ = self._build_features(symbol, days=_LOOKBACK_DAYS)
        if X is None or len(X) < 60:
            return {"error": "insufficient_data", "n_rows": 0 if X is None else len(X)}

        model = GaussianHMM(
            n_components = _N_STATES,
            covariance_type = "diag",
            n_iter          = 200,
            random_state    = 42,
            verbose         = False,
        )
        try:
            model.fit(X)
        except Exception as exc:
            logger.warning(f"HMM fit failed for {symbol}: {exc}")
            return {"error": str(exc)}

        # Assign state labels by ranking mean return of each state
        means      = model.means_[:, 0]   # col 0 = daily return
        state_order= np.argsort(means)[::-1]   # highest return first

        if not self._is_crypto(symbol):
            self._model_spy = model
            self._state_map_spy = self._build_state_map(state_order, model)
            self._save_model("spy", model, self._state_map_spy)
        else:
            self._model_btc = model
            self._state_map_btc = self._build_state_map(state_order, model)
            self._save_model("btc", model, self._state_map_btc)

        self._last_retrain = datetime.datetime.utcnow()
        self._run_detection()

        logger.info(
            f"HMM trained on {symbol} ({len(X)} days). "
            f"State means (return): {means.round(4).tolist()}"
        )
        return {
            "n_samples":    len(X),
            "n_states":     _N_STATES,
            "state_means":  means.round(5).tolist(),
            "trained_at":   self._last_retrain.isoformat(),
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _run_detection(self) -> None:
        """Infer current regime from recent price data."""
        for sym, attr_model, attr_map, attr_regime, attr_probs in [
            ("SPY",     "_model_spy", "_state_map_spy",
             "_current_regime_spy", "_current_probs_spy"),
            ("BTC-USD", "_model_btc", "_state_map_btc",
             "_current_regime_btc", "_current_probs_spy"),  # share probs dict for now
        ]:
            model   = getattr(self, attr_model)
            st_map  = getattr(self, attr_map)

            if model is None:
                # No trained model — use heuristic fallback
                setattr(self, attr_regime, self._heuristic_regime(sym))
                continue

            X, _ = self._build_features(sym, days=_INFERENCE_WINDOW)
            if X is None or len(X) < 5:
                continue

            try:
                _, state_seq = model.decode(X, algorithm="viterbi")
                current_state = int(state_seq[-1])
                regime = st_map.get(current_state, MarketRegime.CALM)
                setattr(self, attr_regime, regime)

                # State probabilities from forward algorithm
                log_proba = model.predict_proba(X)
                last_proba = log_proba[-1]
                probs: dict[MarketRegime, float] = {}
                for state_idx, prob in enumerate(last_proba):
                    mapped = st_map.get(state_idx, MarketRegime.CALM)
                    probs[mapped] = probs.get(mapped, 0.0) + float(prob)
                setattr(self, attr_probs, probs)

            except Exception as exc:
                logger.debug(f"HMM inference failed for {sym}: {exc}")
                setattr(self, attr_regime, self._heuristic_regime(sym))

        self._last_detection = datetime.datetime.utcnow()

    def _heuristic_regime(self, symbol: str) -> MarketRegime:
        """
        Rule-based fallback when no HMM model is trained yet.
        Uses recent price action from yfinance.
        """
        try:
            import yfinance as yf
            df = yf.Ticker(symbol).history(period="30d", interval="1d")
            if df.empty:
                return MarketRegime.CALM
            rets = df["Close"].pct_change().dropna()
            vol  = float(rets.std() * (252 ** 0.5))   # annualized vol
            mom  = float(rets.tail(10).mean())          # recent 10-day mean return

            if vol > 0.35:  return MarketRegime.CHAOTIC
            if vol > 0.22:  return MarketRegime.VOLATILE
            if mom > 0.002: return MarketRegime.MOMENTUM
            if mom < -0.002:return MarketRegime.MEAN_REVERT
            return MarketRegime.CALM
        except Exception:
            return MarketRegime.CALM

    def _build_features(
        self, symbol: str, days: int
    ) -> tuple[Optional[np.ndarray], Optional[list]]:
        """
        Build the observation matrix for HMM training/inference.
        Features per day:
          [0] daily_return       — raw price change
          [1] volatility_5d      — 5-day rolling std (annualized)
          [2] volatility_21d     — 21-day rolling std (annualized)
          [3] volume_ratio       — vol vs 20-day avg (1.0 = normal)
        """
        try:
            import yfinance as yf
            period = f"{days + 30}d"
            df = yf.Ticker(symbol).history(period=period, interval="1d")
            if df.empty or len(df) < 40:
                return None, None

            close  = df["Close"]
            volume = df["Volume"] if "Volume" in df.columns else None

            ret     = close.pct_change()
            vol5    = ret.rolling(5).std()  * (252 ** 0.5)
            vol21   = ret.rolling(21).std() * (252 ** 0.5)
            vol_r   = (volume / volume.rolling(20).mean()) if volume is not None else ret * 0 + 1.0

            features = np.column_stack([
                ret.values,
                vol5.values,
                vol21.values,
                vol_r.values,
            ])

            # Drop NaN rows
            mask     = np.all(np.isfinite(features), axis=1)
            features = features[mask]
            dates    = df.index[mask].tolist()

            return features[-days:], dates[-days:]

        except Exception as exc:
            logger.debug(f"HMM feature build failed for {symbol}: {exc}")
            return None, None

    @staticmethod
    def _build_state_map(
        state_order: np.ndarray, model
    ) -> dict[int, MarketRegime]:
        """
        Map HMM state indices to MarketRegime labels by volatility profile.
        state_order[0] = highest return state → MOMENTUM
        state_order[-1] = lowest return state → MEAN_REVERT
        Middle states separated by volatility → CALM vs CHAOTIC
        """
        vols = model.means_[:, 1]   # col 1 = 5d vol

        mapping: dict[int, MarketRegime] = {}

        # Highest return → MOMENTUM
        mapping[int(state_order[0])] = MarketRegime.MOMENTUM

        # Lowest return → MEAN_REVERT (bearish)
        mapping[int(state_order[-1])] = MarketRegime.MEAN_REVERT

        # Middle two: higher vol → CHAOTIC, lower → CALM
        middle = [int(state_order[1]), int(state_order[2])]
        mid_vols = [(s, vols[s]) for s in middle]
        mid_vols.sort(key=lambda t: t[1], reverse=True)

        mapping[mid_vols[0][0]] = MarketRegime.CHAOTIC   # higher vol
        mapping[mid_vols[1][0]] = MarketRegime.CALM      # lower vol

        return mapping

    # ── Persistence ───────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS hmm_models (
                        name        TEXT PRIMARY KEY,
                        model_json  TEXT NOT NULL,
                        state_map   TEXT NOT NULL,
                        trained_at  TEXT NOT NULL
                    )
                """)
                conn.commit()
        except Exception as exc:
            logger.warning(f"HMM DB init failed: {exc}")

    def _save_model(
        self, name: str, model, state_map: dict[int, MarketRegime]
    ) -> None:
        """Persist HMM parameters to SQLite (JSON-serializable form)."""
        try:
            params = {
                "means":       model.means_.tolist(),
                "covars":      model.covars_.tolist(),
                "transmat":    model.transmat_.tolist(),
                "startprob":   model.startprob_.tolist(),
                "n_components":model.n_components,
            }
            map_serializable = {str(k): v.value for k, v in state_map.items()}
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO hmm_models(name, model_json, state_map, trained_at)"
                    " VALUES (?,?,?,?)",
                    (
                        name,
                        json.dumps(params),
                        json.dumps(map_serializable),
                        datetime.datetime.utcnow().isoformat(),
                    ),
                )
                conn.commit()
        except Exception as exc:
            logger.warning(f"HMM save failed: {exc}")

    def _try_load(self) -> None:
        """Restore HMM parameters from SQLite and reconstruct sklearn model."""
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            return

        try:
            with sqlite3.connect(self._db_path) as conn:
                rows = conn.execute(
                    "SELECT name, model_json, state_map FROM hmm_models"
                ).fetchall()

            for name, model_json, state_map_json in rows:
                params   = json.loads(model_json)
                map_raw  = json.loads(state_map_json)

                model = GaussianHMM(
                    n_components    = params["n_components"],
                    covariance_type = "diag",
                )
                model.means_     = np.array(params["means"])
                model.covars_    = np.array(params["covars"])
                model.transmat_  = np.array(params["transmat"])
                model.startprob_ = np.array(params["startprob"])

                state_map = {
                    int(k): MarketRegime(v) for k, v in map_raw.items()
                }

                if name == "spy":
                    self._model_spy      = model
                    self._state_map_spy  = state_map
                elif name == "btc":
                    self._model_btc      = model
                    self._state_map_btc  = state_map

            if rows:
                logger.info(f"HMM: loaded {len(rows)} saved model(s)")

        except Exception as exc:
            logger.debug(f"HMM load failed (will train fresh): {exc}")

    @staticmethod
    def _is_crypto(symbol: str) -> bool:
        crypto = {"BTC","ETH","SOL","BNB","XRP","ADA","DOGE","AVAX",
                  "BTC-USD","ETH-USD","SOL-USD"}
        return symbol.upper() in crypto


# ── Singleton ─────────────────────────────────────────────────────────────────
REGIME_HMM = RegimeHMM()
