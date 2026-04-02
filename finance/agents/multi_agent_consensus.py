"""
Multi-Agent Consensus Engine
─────────────────────────────
Four independent agents analyze the same asset from different angles.
A trade signal is only generated when at least 3 of 4 agents AGREE on direction.
This dramatically reduces false positives.

THE FOUR AGENTS
───────────────

  Agent 1: CHARTIST
  ─────────────────
  Uses pure technical analysis (RSI, MACD, Bollinger, OBV, momentum).
  Answer: BUY / SELL / HOLD
  Confidence: weighted TA score
  Rationale: "RSI oversold + MACD crossover + above SMA200 → BUY"

  Agent 2: RESEARCHER
  ───────────────────
  Uses news sentiment + Google Trends + Reddit/social signals.
  Answer: BUY / SELL / HOLD
  Confidence: aggregated sentiment score
  Rationale: "Positive news surge (0.72), Trends velocity +0.35 → BUY"

  Agent 3: FUNDAMENTALS
  ─────────────────────
  Uses P/E, revenue growth, analyst consensus, short interest.
  Answer: BUY / SELL / HOLD (stocks) or NEUTRAL (crypto)
  Confidence: fundamental_score
  Rationale: "PE=22, growth=18%, analysts 80% buy, low short → BUY"

  Agent 4: RISK
  ─────────────
  Does NOT vote on direction — it votes on WHETHER to trade.
  Checks: volatility regime, position sizing, daily loss limit,
          market hours, unusual volume, correlation risk.
  Answer: PROCEED / PAUSE
  Confidence: risk-adjusted score
  Rationale: "ATR 1.8%, regime CALM, volume normal → PROCEED"

CONSENSUS RULES
───────────────
  Minimum 3/4 agents must agree on the SAME direction (BUY or SELL)
  AND Risk agent must say PROCEED.

  → 3+ agents agree + Risk = PROCEED → HIGH_CONFIDENCE signal
  → 2 agents agree + Risk = PROCEED → MEDIUM_CONFIDENCE (still emitted)
  → 1 or 0 agents agree → HOLD (no signal)
  → Risk = PAUSE → No signal regardless of agent votes

SIGNAL GRADES
─────────────
  GRADE A: All 3 directional agents agree + Risk PROCEED   → emit immediately
  GRADE B: 2 of 3 agents agree + Risk PROCEED             → emit if EV > threshold
  GRADE C: 1 agent or agents conflict                      → HOLD

FINAL OUTPUT
─────────────
  {
    "symbol":          "AAPL",
    "direction":       "BUY",          ← BUY / SELL / HOLD
    "grade":           "A",
    "confidence":      0.74,
    "agents": {
      "chartist":      {"vote":"BUY",  "confidence":0.72, "rationale":"..."},
      "researcher":    {"vote":"BUY",  "confidence":0.68, "rationale":"..."},
      "fundamentals":  {"vote":"BUY",  "confidence":0.80, "rationale":"..."},
      "risk":          {"vote":"PROCEED", "confidence":0.85, "rationale":"..."},
    },
    "agreement_count": 3,
    "ev_pct":          0.028,          ← expected value after costs (2.8%)
    "entry_price":     182.50,
    "stop_loss_pct":   0.015,          ← suggested stop loss (1.5%)
    "take_profit_pct": 0.035,          ← suggested take profit (3.5%)
    "ml_prediction":   {"direction":"BUY", "p_up":0.71, "confidence":0.65},
    "reasoning":       "3/3 agents agree BUY. Chartist: RSI oversold...",
  }
"""

from __future__ import annotations

import datetime
import logging
from typing import Optional

from ..models import AssetClass, MarketRegime, MappedEvent
from ..config import FINANCE_CONFIG
from ..intelligence.correlation_graph import CORR_GRAPH
from ..intelligence.regime_hmm import REGIME_HMM

logger = logging.getLogger("volta.finance.consensus")

# ── Thresholds ─────────────────────────────────────────────────────────────────
_MIN_AGENTS_TO_SIGNAL = 2        # Minimum directional agents agreeing
_TRADING_COST_PCT     = 0.0015   # 0.15% round-trip cost
_MIN_EV_TO_EMIT       = 0.005    # 0.5% minimum expected value after costs
_GRADE_A_AGENTS       = 3        # All 3 directional agents agree
_GRADE_B_AGENTS       = 2        # 2 of 3 agree


class AgentVote:
    """Represents a single agent's vote."""
    def __init__(
        self,
        agent:      str,
        vote:       str,          # "BUY" / "SELL" / "HOLD" / "PROCEED" / "PAUSE"
        confidence: float,        # 0-1
        rationale:  str,
        signals:    list[str],    # bullet-point signal list for dashboard
    ):
        self.agent      = agent
        self.vote       = vote
        self.confidence = confidence
        self.rationale  = rationale
        self.signals    = signals


class MultiAgentConsensus:
    """
    Runs four agents on a single asset and returns a consensus signal.
    Stateless — call .run() for every new batch of events.
    """

    def run(
        self,
        symbol:          str,
        asset_class:     AssetClass,
        events:          list[MappedEvent],
        ta_features:     dict,
        fundamentals:    dict,
        ml_prediction:   dict,
        entry_price:     float,
        regime:          MarketRegime    = MarketRegime.CALM,
        sentiment:       float           = 0.0,
        news_sentiment:  float           = 0.0,
        reddit_sentiment:float           = 0.0,
        trend_score:     float           = 0.0,
        trend_velocity:  float           = 0.0,
        daily_pnl_pct:   float           = 0.0,
        use_hmm_regime:  bool            = True,   # override regime with live HMM
    ) -> Optional[dict]:
        """
        Run all five agents and compute consensus.
        Returns consensus dict or None if no signal.
        """

        # ── Live HMM regime override ──────────────────────────────────────────
        if use_hmm_regime:
            try:
                live_regime = REGIME_HMM.detect(symbol)
                if live_regime != regime:
                    logger.debug(
                        f"{symbol}: HMM regime override {regime.value} → {live_regime.value}"
                    )
                    regime = live_regime
            except Exception as exc:
                logger.debug(f"HMM regime failed: {exc}")

        # ── Run each agent ────────────────────────────────────────────────────
        chartist          = self._agent_chartist(ta_features)
        researcher        = self._agent_researcher(sentiment, news_sentiment, reddit_sentiment,
                                                   trend_score, trend_velocity, events)
        fundamentals_vote = self._agent_fundamentals(fundamentals, asset_class)
        correlation       = self._agent_correlation(symbol, ml_prediction.get("direction","HOLD"))
        risk              = self._agent_risk(ta_features, entry_price, regime, daily_pnl_pct,
                                             asset_class)

        agents = {
            "chartist":     chartist,
            "researcher":   researcher,
            "fundamentals": fundamentals_vote,
            "correlation":  correlation,
            "risk":         risk,
        }

        # ── Risk veto ─────────────────────────────────────────────────────────
        if risk.vote == "PAUSE":
            logger.debug(f"{symbol}: Risk agent PAUSE — no signal. {risk.rationale}")
            return self._no_signal(symbol, agents, "risk_veto")

        # ── Count directional votes (4 directional agents now) ───────────────
        directional = [chartist, researcher, fundamentals_vote, correlation]
        buy_votes   = [a for a in directional if a.vote == "BUY"]
        sell_votes  = [a for a in directional if a.vote == "SELL"]

        n_buy  = len(buy_votes)
        n_sell = len(sell_votes)

        # Also factor in ML model vote
        ml_dir = ml_prediction.get("direction", "HOLD")
        ml_conf= ml_prediction.get("confidence", 0.0)
        if ml_dir == "BUY"  and ml_conf > 0.5:
            n_buy  += 0.5    # ML counts as half a vote
        elif ml_dir == "SELL" and ml_conf > 0.5:
            n_sell += 0.5

        direction  = "BUY"  if n_buy >= n_sell else "SELL"
        agreement  = n_buy  if direction == "BUY" else n_sell

        if agreement < _MIN_AGENTS_TO_SIGNAL:
            logger.debug(f"{symbol}: Only {agreement} agents agree — HOLD")
            return self._no_signal(symbol, agents, "insufficient_agreement")

        # ── Grade (now 4 directional agents) ──────────────────────────────────
        # Grade A = 4/4 or 3/4 agree  |  Grade B = 2/4 agree (if EV passes)
        grade = "A" if agreement >= 3 else "B"

        # Correlation divergence flag: if correlation says DIVERGE, cap at grade B
        if correlation.vote == "HOLD" and grade == "A":
            grade = "B"
            logger.debug(f"{symbol}: Correlation agent divergence → grade downgraded to B")

        # ── Confidence = weighted average of agreeing agents ──────────────────
        agreeing = [a for a in directional if a.vote == direction]
        if agreeing:
            avg_conf = sum(a.confidence for a in agreeing) / len(agreeing)
        else:
            avg_conf = 0.5

        # Blend in ML confidence
        if ml_dir == direction:
            avg_conf = avg_conf * 0.70 + ml_conf * 0.30

        # Regime adjustment
        regime_adj = self._regime_adjustment(regime)
        final_conf = min(0.95, avg_conf * regime_adj)

        # ── Expected value ────────────────────────────────────────────────────
        atr_pct    = ta_features.get("atr_pct", 0.02)
        magnitude  = ml_prediction.get("magnitude", atr_pct * 1.5)
        p_up       = ml_prediction.get("p_up", 0.5)
        p_down     = ml_prediction.get("p_down", 0.5)

        if direction == "BUY":
            ev = (p_up * magnitude) - (p_down * magnitude * 0.5) - _TRADING_COST_PCT
        else:
            ev = (p_down * magnitude) - (p_up * magnitude * 0.5) - _TRADING_COST_PCT

        if ev < _MIN_EV_TO_EMIT and grade == "B":
            logger.debug(f"{symbol}: EV {ev:.3f} below threshold — skipping grade B signal")
            return self._no_signal(symbol, agents, "low_ev")

        # ── Stop loss / Take profit ───────────────────────────────────────────
        # Based on ATR: stop = 1x ATR, TP = 2.5x ATR
        stop_pct   = atr_pct * 1.0
        profit_pct = atr_pct * 2.5

        # ── Build rationale ───────────────────────────────────────────────────
        all_signals = []
        for a in agreeing:
            all_signals.extend(a.signals)

        reasoning = (
            f"{int(agreement)}/3 agents agree {direction} "
            f"(grade {grade}, confidence {final_conf:.0%}). "
            f"ML model: {ml_dir} ({ml_conf:.0%}). "
            f"Key signals: {'; '.join(all_signals[:4])}."
        )

        result = {
            "symbol":           symbol,
            "asset_class":      asset_class.value,
            "direction":        direction,
            "grade":            grade,
            "confidence":       round(final_conf, 4),
            "agreement_count":  int(agreement),
            "ev_pct":           round(ev, 4),
            "entry_price":      entry_price,
            "stop_loss_pct":    round(stop_pct, 4),
            "take_profit_pct":  round(profit_pct, 4),
            "ml_prediction":    ml_prediction,
            "reasoning":        reasoning,
            "regime":           regime.value,
            "agents": {
                k: {
                    "vote":       v.vote,
                    "confidence": round(v.confidence, 4),
                    "rationale":  v.rationale,
                    "signals":    v.signals,
                }
                for k, v in agents.items()
            },
            "timestamp": datetime.datetime.utcnow().isoformat(),
        }

        logger.info(
            f"SIGNAL {symbol}: {direction} grade={grade} conf={final_conf:.1%} "
            f"EV={ev:.2%} | Agents: {int(agreement)}/3 agree"
        )
        return result

    # ── Agent 1: Chartist ─────────────────────────────────────────────────────

    def _agent_chartist(self, ta: dict) -> AgentVote:
        """Pure technical analysis agent."""
        if not ta:
            return AgentVote("chartist", "HOLD", 0.0, "No TA data", [])

        # ta_features is the raw TA dict from TA.compute()
        # rsi_14 and stoch_k are ALREADY in 0-100 scale (not normalized)
        rsi     = ta.get("rsi_14", 50.0)          # 0-100 scale
        macd    = ta.get("macd_hist", 0.0)
        bb_pos  = ta.get("bb_pos", 0.5)
        trend   = ta.get("price_vs_sma200", 0.0)
        mom_21d = ta.get("mom_21d", 0.0)
        golden  = ta.get("golden_cross", 0.0)
        vol_r   = ta.get("volume_ratio", 1.0)
        stoch_k = ta.get("stoch_k", 50.0)         # 0-100 scale
        obv     = ta.get("obv_trend", 0.0)
        cross_up= ta.get("macd_cross_up", 0.0)
        macd_bull = ta.get("macd_bullish", 0.0)

        bullish_signals = []
        bearish_signals = []
        score = 0.0

        # RSI
        if rsi < 30:
            score += 0.25; bullish_signals.append(f"RSI oversold ({rsi:.0f})")
        elif rsi < 45:
            score += 0.10; bullish_signals.append(f"RSI neutral-low ({rsi:.0f})")
        elif rsi > 70:
            score -= 0.25; bearish_signals.append(f"RSI overbought ({rsi:.0f})")
        elif rsi > 60:
            score -= 0.10; bearish_signals.append(f"RSI elevated ({rsi:.0f})")

        # MACD
        if cross_up:
            score += 0.20; bullish_signals.append("MACD bullish crossover")
        elif macd_bull:
            score += 0.12; bullish_signals.append("MACD above signal line")
        else:
            score -= 0.12; bearish_signals.append("MACD below signal line")

        # Trend
        if trend > 0.02:
            score += 0.15; bullish_signals.append(f"Above SMA200 (+{trend:.1%})")
        elif trend < -0.02:
            score -= 0.15; bearish_signals.append(f"Below SMA200 ({trend:.1%})")

        # Golden/Death cross
        if golden > 0:
            score += 0.10; bullish_signals.append("Golden cross (EMA9 > SMA50)")
        elif golden < 0:
            score -= 0.10; bearish_signals.append("Death cross (EMA9 < SMA50)")

        # Bollinger
        if bb_pos < 0.15:
            score += 0.10; bullish_signals.append("Near BB lower band (oversold)")
        elif bb_pos > 0.85:
            score -= 0.10; bearish_signals.append("Near BB upper band (overbought)")

        # OBV
        if obv > 0:
            score += 0.05; bullish_signals.append("OBV rising (accumulation)")
        elif obv < 0:
            score -= 0.05; bearish_signals.append("OBV falling (distribution)")

        # Volume
        if vol_r > 1.8:
            if score > 0:
                score += 0.05; bullish_signals.append(f"Volume spike {vol_r:.1f}x avg")
            else:
                score -= 0.05; bearish_signals.append(f"Volume spike {vol_r:.1f}x avg")

        # Determine vote
        confidence = min(0.90, abs(score))
        if score > 0.15:
            vote = "BUY"
            signals = bullish_signals[:4]
        elif score < -0.15:
            vote = "SELL"
            signals = bearish_signals[:4]
        else:
            vote = "HOLD"
            signals = ["Mixed signals — no clear technical edge"]

        rationale = f"TA score {score:+.2f}: " + (
            f"Bullish: {', '.join(bullish_signals[:2])}" if bullish_signals else
            f"Bearish: {', '.join(bearish_signals[:2])}" if bearish_signals else
            "Neutral"
        )
        return AgentVote("chartist", vote, confidence, rationale, signals)

    # ── Agent 2: Researcher ───────────────────────────────────────────────────

    def _agent_researcher(
        self,
        sentiment:        float,
        news_sentiment:   float,
        reddit_sentiment: float,
        trend_score:      float,
        trend_velocity:   float,
        events:           list[MappedEvent],
    ) -> AgentVote:
        """News, social media, and Google Trends sentiment agent."""
        signals = []
        score   = 0.0
        n_sources = 0

        # News sentiment
        if abs(news_sentiment) > 0.05:
            score += news_sentiment * 0.40
            n_sources += 1
            if news_sentiment > 0.2:
                signals.append(f"Positive news sentiment ({news_sentiment:+.2f})")
            elif news_sentiment < -0.2:
                signals.append(f"Negative news sentiment ({news_sentiment:+.2f})")

        # Reddit/social
        if abs(reddit_sentiment) > 0.05:
            score += reddit_sentiment * 0.25
            n_sources += 1
            if abs(reddit_sentiment) > 0.3:
                signals.append(f"Reddit {'bullish' if reddit_sentiment > 0 else 'bearish'} "
                               f"({reddit_sentiment:+.2f})")

        # Google Trends velocity
        if abs(trend_velocity) > 0.10:
            score += trend_velocity * 0.20
            n_sources += 1
            if trend_velocity > 0.2:
                signals.append(f"Search attention spiking (velocity {trend_velocity:+.2f})")
            elif trend_velocity < -0.2:
                signals.append(f"Search interest dropping (velocity {trend_velocity:+.2f})")

        # High trend score = attention is elevated
        if trend_score > 70:
            score += 0.05
            signals.append(f"Google Trends score {trend_score:.0f}/100 (high attention)")

        # Event quality
        tier1_events = [e for e in events if e.source_tier.value == "tier1"]
        if tier1_events:
            score += sentiment * 0.15
            n_sources += 1
            signals.append(f"{len(tier1_events)} Tier-1 source(s) confirming")

        if n_sources == 0:
            return AgentVote("researcher", "HOLD", 0.0, "No sentiment data available", [])

        # Confidence scales with number of sources and signal strength
        confidence = min(0.85, abs(score) * (1 + n_sources * 0.15))

        if score > 0.15:
            vote = "BUY"
            rationale = f"Positive sentiment {score:+.2f} across {n_sources} sources"
        elif score < -0.15:
            vote = "SELL"
            rationale = f"Negative sentiment {score:+.2f} across {n_sources} sources"
        else:
            vote = "HOLD"
            rationale = f"Mixed/weak sentiment {score:+.2f}"
            signals = ["Sentiment too weak for directional signal"]

        return AgentVote("researcher", vote, confidence, rationale, signals)

    # ── Agent 3: Fundamentals ─────────────────────────────────────────────────

    def _agent_fundamentals(
        self, fund: dict, asset_class: AssetClass
    ) -> AgentVote:
        """Company health and valuation agent."""
        if asset_class == AssetClass.CRYPTO:
            # Crypto: always neutral on fundamentals
            return AgentVote(
                "fundamentals", "HOLD", 0.5,
                "Crypto: no traditional fundamentals",
                ["Fundamental analysis N/A for crypto"]
            )

        score   = fund.get("fundamental_score", 0.5)
        pe      = fund.get("pe_trailing", 0.0) or 0.0
        growth  = fund.get("revenue_growth", 0.0) or 0.0
        upside  = fund.get("analyst_upside", 0.0) or 0.0
        short_f = fund.get("short_float", 0.0) or 0.0
        rec     = fund.get("recommendation", "") or ""
        surprise= fund.get("earnings_surprise", 0.0) or 0.0
        buy_pct = fund.get("analyst_buy_pct", 0.5) or 0.5

        signals = []
        bias    = 0.0

        # Valuation
        if 8 <= pe <= 25:
            bias += 0.15; signals.append(f"Fair valuation (P/E {pe:.1f})")
        elif pe > 60:
            bias -= 0.15; signals.append(f"High valuation (P/E {pe:.1f})")

        # Growth
        if growth > 0.15:
            bias += 0.20; signals.append(f"Strong revenue growth ({growth:.0%})")
        elif growth < -0.05:
            bias -= 0.20; signals.append(f"Revenue declining ({growth:.0%})")

        # Analyst consensus
        if upside > 0.10:
            bias += 0.15; signals.append(f"Analyst upside {upside:.0%}")
        elif upside < -0.05:
            bias -= 0.15; signals.append(f"Analyst downside {upside:.0%}")

        if buy_pct > 0.70:
            bias += 0.10; signals.append(f"{buy_pct:.0%} analysts rate BUY")
        elif buy_pct < 0.30:
            bias -= 0.10; signals.append(f"Only {buy_pct:.0%} analysts rate BUY")

        # Short interest
        if short_f > 0.20:
            bias -= 0.15; signals.append(f"High short interest {short_f:.0%}")
        elif short_f < 0.05:
            bias += 0.05; signals.append(f"Low short interest {short_f:.0%}")

        # Earnings surprise
        if surprise > 0.05:
            bias += 0.10; signals.append(f"Earnings beat {surprise:.0%}")
        elif surprise < -0.05:
            bias -= 0.10; signals.append(f"Earnings miss {surprise:.0%}")

        # Recommendation
        if rec in ("buy", "strong_buy"):
            bias += 0.05
        elif rec in ("sell", "underperform"):
            bias -= 0.05

        confidence = min(0.90, abs(bias) + score * 0.3)

        if bias > 0.15:
            vote = "BUY"
            rationale = f"Healthy fundamentals: score={score:.2f}, growth={growth:.0%}, upside={upside:.0%}"
        elif bias < -0.15:
            vote = "SELL"
            rationale = f"Weak fundamentals: score={score:.2f}, growth={growth:.0%}"
        else:
            vote = "HOLD"
            rationale = f"Mixed fundamentals: score={score:.2f}"

        return AgentVote("fundamentals", vote, confidence, rationale, signals[:4])

    # ── Agent 4: Correlation (GNN-Lite) ───────────────────────────────────────

    def _agent_correlation(self, symbol: str, ml_direction: str) -> AgentVote:
        """
        GNN-lite correlation agent.
        Checks whether sector peers are moving in the same direction.
        - Sector-wide move  → confirms signal (BUY/SELL with high confidence)
        - Isolated move     → neutral (HOLD, lower confidence)
        - Diverging sector  → contrarian warning (HOLD, flags divergence)
        """
        direction = ml_direction if ml_direction in ("BUY", "SELL") else "BUY"

        try:
            corr = CORR_GRAPH.check_confirmation(symbol, direction, n_peers=3)
        except Exception as exc:
            logger.debug(f"Correlation agent error: {exc}")
            return AgentVote(
                "correlation", "HOLD", 0.3,
                "Correlation data unavailable", ["No peer data"]
            )

        score      = corr["confirmation_score"]
        strength   = corr["sector_strength"]
        conf_pct   = corr["peer_confirmation_pct"]
        avg_corr   = corr["peer_correlation"]
        peers      = corr["peers_checked"]
        diverge    = corr["divergence_flag"]

        signals = []

        if strength == "sector_wide":
            vote = direction
            confidence = min(0.85, score)
            signals.append(f"Sector-wide {direction}: {conf_pct:.0%} of peers confirm")
            if avg_corr > 0.6:
                signals.append(f"High peer correlation ({avg_corr:.2f})")
        elif strength == "partial":
            vote = direction
            confidence = min(0.55, score)
            signals.append(f"Partial sector confirmation ({conf_pct:.0%} peers)")
        elif diverge:
            vote = "HOLD"
            confidence = 0.65
            signals.append(f"⚠ Sector divergence: {symbol} moving against peers")
            signals.append(f"Only {conf_pct:.0%} of {len(peers)} peers confirm")
        else:
            vote = "HOLD"
            confidence = 0.35
            signals.append(f"Isolated move: sector not confirming ({strength})")

        # Add sector context
        sector = corr.get("sector", "UNKNOWN")
        signals.append(f"Sector: {sector}")

        # HMM regime context
        try:
            regime_note = REGIME_HMM.explain(symbol).split("|")[0].strip()
            signals.append(regime_note)
        except Exception:
            pass

        rationale = (
            f"Correlation: {strength}, {conf_pct:.0%} peers confirm {direction}. "
            f"Avg peer correlation: {avg_corr:.2f}. "
            f"{'DIVERGENCE FLAG' if diverge else 'No divergence'}"
        )
        return AgentVote("correlation", vote, confidence, rationale, signals[:4])

    # ── Agent 5: Risk ─────────────────────────────────────────────────────────

    def _agent_risk(
        self,
        ta:            dict,
        entry_price:   float,
        regime:        MarketRegime,
        daily_pnl_pct: float,
        asset_class:   AssetClass,
    ) -> AgentVote:
        """
        Risk management agent. Votes PROCEED or PAUSE.
        Does not vote on direction — only on whether it's safe to trade.
        """
        signals = []
        risk_score = 1.0   # starts at max (1 = safe), decreases with risk

        # Daily loss limit check
        if daily_pnl_pct < -FINANCE_CONFIG.daily_loss_limit_pct:
            return AgentVote(
                "risk", "PAUSE", 1.0,
                f"Daily loss limit hit ({daily_pnl_pct:.1%})",
                ["Daily loss limit reached — trading paused"]
            )

        # Market regime
        if regime == MarketRegime.CHAOTIC:
            risk_score -= 0.30
            signals.append("CHAOTIC regime — very high risk")
        elif regime == MarketRegime.VOLATILE:
            risk_score -= 0.15
            signals.append("VOLATILE regime — elevated risk")
        elif regime == MarketRegime.MOMENTUM:
            risk_score += 0.05
            signals.append("MOMENTUM regime — trend trades favored")

        # Volatility check
        atr_pct = ta.get("atr_pct", 0.02)
        if atr_pct > 0.05:   # >5% ATR is very high
            risk_score -= 0.20
            signals.append(f"Very high volatility (ATR {atr_pct:.1%})")
        elif atr_pct > 0.03:
            risk_score -= 0.10
            signals.append(f"Elevated volatility (ATR {atr_pct:.1%})")
        else:
            signals.append(f"Normal volatility (ATR {atr_pct:.1%})")

        # Volume spike — unusual activity
        vol_ratio = ta.get("volume_ratio", 1.0)
        if vol_ratio > 5.0:
            risk_score -= 0.10
            signals.append(f"Extreme volume spike ({vol_ratio:.1f}x) — possible manipulation")

        # Crypto gets extra risk penalty (higher beta)
        if asset_class == AssetClass.CRYPTO:
            risk_score -= 0.05
            signals.append("Crypto: extra volatility buffer applied")

        # Entry price check
        if entry_price <= 0:
            return AgentVote(
                "risk", "PAUSE", 1.0,
                "No valid entry price",
                ["Cannot determine entry price — no live data"]
            )

        confidence = max(0.1, min(1.0, risk_score))

        if risk_score < 0.50:
            vote = "PAUSE"
            rationale = f"Risk score {risk_score:.2f} — too risky to trade now"
        else:
            vote = "PROCEED"
            rationale = f"Risk score {risk_score:.2f} — acceptable risk parameters"

        return AgentVote("risk", vote, confidence, rationale, signals[:3])

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _regime_adjustment(regime: MarketRegime) -> float:
        """Confidence multiplier based on market regime."""
        return {
            MarketRegime.MOMENTUM:    1.10,
            MarketRegime.CALM:        1.00,
            MarketRegime.MEAN_REVERT: 0.95,
            MarketRegime.VOLATILE:    0.85,
            MarketRegime.CHAOTIC:     0.70,
        }.get(regime, 1.00)

    @staticmethod
    def _no_signal(symbol: str, agents: dict, reason: str) -> None:
        logger.debug(f"{symbol}: No signal ({reason})")
        return None


# ── Singleton ─────────────────────────────────────────────────────────────────
CONSENSUS = MultiAgentConsensus()
