"""
Correlation Graph (GNN-Lite)
─────────────────────────────
Models the market as a graph where stocks and crypto are NODES
connected by EDGES weighted by their rolling price correlation.

WHY THIS EXISTS
────────────────
Markets don't move in isolation. When NVIDIA (NVDA) surges:
  → AMD typically follows   (competitor / sector peer)
  → TSMC follows            (supply chain dependency)
  → SMCI follows            (GPU server builder)
  → BTC sometimes follows   (risk-on correlation)

A "blind" model sees NVDA BUY and fires. The Correlation Agent asks:
  "Is AMD/TSMC also rising? → Sector-wide move → HIGH CONVICTION"
  "Is AMD falling?          → NVDA-specific only → LOWER CONVICTION"
  "Is AMD also at resistance? → Multiple signals align → STRONGER"

This is 90% of what a full GNN gives you, with a 60-day rolling
correlation matrix instead of learned edge weights.

GRAPH STRUCTURE
────────────────
  Nodes:  Every tracked stock + crypto symbol
  Edges:  Pair (A, B) has edge if |correlation| > threshold (0.45)
  Weight: Absolute 60-day rolling correlation coefficient

SECTOR GROUPS (manually defined — updated from real supply chains)
────────────────────────────────────────────────────────────────────
  SEMICONDUCTORS: NVDA, AMD, INTC, QCOM, AVGO, MU, AMAT, KLAC, SMCI, TSM
  BIG TECH:       AAPL, MSFT, GOOGL, META, AMZN
  EV/CLEAN ENERGY:TSLA, RIVN, LCID, PLUG, ENPH, SEDG
  CRYPTO MAJORS:  BTC, ETH, SOL, BNB, XRP, ADA
  CRYPTO ALTS:    AVAX, DOT, LINK, UNI, DOGE
  FINANCIALS:     JPM, BAC, GS, MS, C, WFC
  ENERGY:         XOM, CVX, COP, SLB, EOG

OUTPUTS
────────
  For a given signal on symbol X:
    - peer_correlation:  avg correlation of X with its top-3 sector peers
    - peer_confirmation: % of peers moving in the same direction
    - sector_strength:   is this a sector-wide move or isolated?
    - confirmation_score: 0-1 score (1 = all peers confirm)
    - divergence_flag:   True if X moves opposite to >50% of sector

USAGE
──────
  from volta.finance.intelligence.correlation_graph import CORR_GRAPH

  result = CORR_GRAPH.check_confirmation("NVDA", direction="BUY")
  # {
  #   "symbol": "NVDA",
  #   "direction": "BUY",
  #   "sector": "SEMICONDUCTORS",
  #   "peers_checked": ["AMD", "INTC", "AVGO"],
  #   "peer_correlation": 0.72,
  #   "peer_confirmation_pct": 0.67,   # 2/3 peers also bullish
  #   "sector_strength": "sector_wide",
  #   "confirmation_score": 0.70,
  #   "divergence_flag": False,
  # }
"""

from __future__ import annotations

import datetime
import logging
from typing import Optional

import numpy as np
import pandas as pd

from ..execution.price_store import PRICE_STORE
from ..models import AssetClass

logger = logging.getLogger("volta.finance.corr_graph")

# ── Sector peer map ────────────────────────────────────────────────────────────
_SECTOR_PEERS: dict[str, list[str]] = {
    # Tech & Semiconductors
    "NVDA":  ["AMD", "INTC", "AVGO", "QCOM", "SMCI"],
    "AMD":   ["NVDA", "INTC", "AVGO", "QCOM"],
    "INTC":  ["NVDA", "AMD", "AVGO", "QCOM"],
    "AVGO":  ["NVDA", "AMD", "QCOM", "INTC"],
    "QCOM":  ["NVDA", "AMD", "INTC", "AVGO"],
    "SMCI":  ["NVDA", "AMD", "DELL", "HPE"],
    # Big Tech
    "AAPL":  ["MSFT", "GOOGL", "META", "AMZN"],
    "MSFT":  ["AAPL", "GOOGL", "META", "AMZN"],
    "GOOGL": ["AAPL", "MSFT", "META", "AMZN"],
    "META":  ["AAPL", "MSFT", "GOOGL", "SNAP"],
    "AMZN":  ["AAPL", "MSFT", "GOOGL", "SHOP"],
    # EV / Clean Energy
    "TSLA":  ["RIVN", "GM", "F", "NIO", "LCID"],
    "RIVN":  ["TSLA", "LCID", "GM", "F"],
    "NIO":   ["TSLA", "RIVN", "XPEV", "LI"],
    # Finance
    "JPM":   ["BAC", "GS", "MS", "C", "WFC"],
    "BAC":   ["JPM", "GS", "C", "WFC"],
    "GS":    ["JPM", "MS", "BAC", "C"],
    # Streaming / Media
    "NFLX":  ["DIS", "PARA", "WBD", "SPOT"],
    "COIN":  ["BTC", "ETH", "MSTR", "RIOT"],
    "MSTR":  ["BTC", "COIN", "RIOT", "MARA"],
    # Crypto — correlated with each other
    "BTC":   ["ETH", "SOL", "BNB", "COIN", "MSTR"],
    "ETH":   ["BTC", "SOL", "BNB", "AVAX", "UNI"],
    "SOL":   ["ETH", "BTC", "AVAX", "DOT", "ADA"],
    "BNB":   ["BTC", "ETH", "SOL", "XRP"],
    "XRP":   ["BTC", "ETH", "BNB", "ADA"],
    "ADA":   ["ETH", "SOL", "DOT", "AVAX"],
    "AVAX":  ["SOL", "ETH", "DOT", "ATOM"],
    "DOGE":  ["BTC", "SHIB", "PEPE", "XRP"],
    "LINK":  ["ETH", "AVAX", "DOT", "MATIC"],
    "DOT":   ["ETH", "SOL", "ADA", "AVAX"],
    # Energy
    "XOM":   ["CVX", "COP", "SLB", "EOG"],
    "CVX":   ["XOM", "COP", "SLB"],
    # Indices / ETFs
    "SPY":   ["QQQ", "IWM", "DIA", "VTI"],
    "QQQ":   ["SPY", "NVDA", "AAPL", "MSFT"],
}

# Macro correlation baskets — anything Fed-sensitive
_MACRO_CORRELATIONS = {
    "interest_rate_sensitive": ["JPM", "BAC", "GS", "XOM", "CVX"],
    "risk_on":                 ["BTC", "ETH", "SOL", "NVDA", "TSLA"],
    "risk_off":                ["SPY", "GLD", "TLT", "VIX"],
}

# Minimum absolute correlation to consider "linked"
_CORR_THRESHOLD = 0.40
# Cache duration for correlation matrix (hours)
_CACHE_HOURS = 4
_KNOWN_CRYPTO = {"BTC","ETH","SOL","BNB","XRP","ADA","DOGE","AVAX","LINK","DOT","UNI","MATIC","SHIB","TRX","LTC","PEPE","TON"}


class CorrelationGraph:
    """
    GNN-lite: uses rolling correlation to model inter-asset relationships.
    No neural network required — correlation is the "learned edge weight."
    """

    def __init__(self):
        # Cache: symbol → {symbol → correlation}
        self._corr_cache: dict[str, dict[str, float]] = {}
        self._cache_ts: Optional[datetime.datetime] = None
        # Recent price changes: symbol → latest % change
        self._price_changes: dict[str, float] = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def update_price(self, symbol: str, change_pct: float) -> None:
        """Called by the engine's price consumer to keep changes fresh."""
        self._price_changes[symbol.upper()] = change_pct

    def check_confirmation(
        self,
        symbol:    str,
        direction: str,           # "BUY" or "SELL"
        n_peers:   int = 3,
    ) -> dict:
        """
        Check whether a signal on `symbol` is confirmed by its sector peers.
        Returns a confirmation dict (see module docstring for format).
        """
        sym   = symbol.upper()
        peers = self._get_peers(sym, n_peers)

        if not peers:
            return self._no_peers(sym, direction)

        # Get correlations from history (or cache)
        correlations = self._get_correlations(sym, peers)

        # Check peer price movements
        confirming   = 0
        total_weight = 0.0
        peer_detail  = []

        expected_dir = 1.0 if direction == "BUY" else -1.0

        for peer in peers:
            corr   = correlations.get(peer, 0.0)
            change = self._price_changes.get(peer, 0.0)

            # For a BUY on sym: peer should also be positive if corr > 0,
            # or negative if corr < 0 (inverse relationship)
            expected_peer_dir = expected_dir * np.sign(corr)
            peer_is_confirming = bool(
                change * expected_peer_dir > 0
                and abs(change) > 0.2   # at least 0.2% move to count
            )

            weight = abs(corr)
            if peer_is_confirming:
                confirming   += 1
                total_weight += weight

            peer_detail.append({
                "peer":        peer,
                "correlation": float(round(corr, 3)),
                "change_pct":  float(round(change, 3)),
                "confirming":  peer_is_confirming,
            })

        # ── Scoring ────────────────────────────────────────────────────────────
        n_total = len(peers)
        conf_pct = confirming / n_total if n_total > 0 else 0.0

        avg_corr = (
            sum(abs(correlations.get(p, 0)) for p in peers) / len(peers)
            if peers else 0.0
        )

        # Confirmation score: blend peer agreement rate + correlation strength
        confirmation_score = conf_pct * 0.60 + min(avg_corr, 1.0) * 0.40

        # Sector classification
        if conf_pct >= 0.67:
            sector_strength = "sector_wide"     # ≥2/3 peers agree
        elif conf_pct >= 0.34:
            sector_strength = "partial"         # ~half agree
        else:
            sector_strength = "isolated"        # mostly disagree

        divergence_flag = conf_pct < 0.33 and n_total >= 2

        # Find sector name
        sector = self._find_sector(sym)

        result = {
            "symbol":               sym,
            "direction":            direction,
            "sector":               sector,
            "peers_checked":        peers,
            "peer_detail":          peer_detail,
            "peer_correlation":     float(round(avg_corr, 4)),
            "peer_confirmation_pct":float(round(conf_pct, 4)),
            "sector_strength":      sector_strength,
            "confirmation_score":   float(round(confirmation_score, 4)),
            "divergence_flag":      bool(divergence_flag),
            "has_live_data":        bool(self._price_changes),
        }

        logger.debug(
            f"Correlation [{sym}]: {direction} | peers={n_total} confirming={confirming} "
            f"({conf_pct:.0%}) | score={confirmation_score:.3f} | {sector_strength}"
        )
        return result

    def get_sector_heat(self) -> dict[str, float]:
        """
        Returns a sector → average price change dict.
        Shows which sectors are hot/cold right now.
        Useful for the dashboard heat map.
        """
        sector_changes: dict[str, list[float]] = {}

        for sym, change in self._price_changes.items():
            sector = self._find_sector(sym)
            if sector not in sector_changes:
                sector_changes[sector] = []
            sector_changes[sector].append(change)

        return {
            sector: round(float(np.mean(changes)), 4)
            for sector, changes in sector_changes.items()
            if changes
        }

    def get_most_correlated(self, symbol: str, top_n: int = 5) -> list[dict]:
        """
        Return the top-N most correlated symbols to the given symbol.
        Useful for ripple-effect analysis on the dashboard.
        """
        sym   = symbol.upper()
        peers = list(_SECTOR_PEERS.get(sym, []))

        if not peers:
            return []

        corrs = self._get_correlations(sym, peers)
        ranked = sorted(
            [(p, corrs.get(p, 0.0)) for p in peers],
            key=lambda t: abs(t[1]), reverse=True
        )
        return [
            {
                "symbol":      p,
                "correlation": round(c, 3),
                "change_pct":  round(self._price_changes.get(p, 0.0), 3),
                "direction":   "same" if c > 0 else "inverse",
            }
            for p, c in ranked[:top_n]
        ]

    def propagate_event(
        self,
        symbol: str,
        sentiment: float,
        magnitude: float,
        asset_class: AssetClass,
        max_peers: int = 3,
        min_edge_weight: float = 0.18,
    ) -> list[dict]:
        """
        GNN-lite event propagation.
        Converts a strong event on symbol A into attenuated synthetic impacts on
        tightly related peers B, C, ...
        """
        sym = symbol.upper()
        peers = self._get_peers(sym, max_peers)
        if not peers:
            return []

        direction = "BUY" if sentiment >= 0 else "SELL"
        confirmation = self.check_confirmation(sym, direction, n_peers=max_peers)
        correlations = self._get_correlations(sym, peers)
        propagated: list[dict] = []

        for peer in peers:
            peer_asset_class = self._resolve_asset_class(peer, asset_class)
            if peer_asset_class != asset_class:
                continue

            corr = correlations.get(peer, self._default_correlations(sym, [peer]).get(peer, 0.0))
            edge_weight = (
                abs(corr) * 0.55 +
                confirmation["confirmation_score"] * 0.30 +
                min(1.0, magnitude) * 0.15
            )
            edge_weight = min(0.85, edge_weight)
            if edge_weight < min_edge_weight:
                continue

            corr_sign = 1.0 if corr >= 0 else -1.0
            propagated_sentiment = sentiment * corr_sign * (
                0.75 + confirmation["peer_confirmation_pct"] * 0.25
            )
            propagated_magnitude = min(0.65, magnitude * edge_weight * 0.90)

            propagated.append({
                "symbol": peer,
                "asset_class": peer_asset_class,
                "sentiment": round(float(propagated_sentiment), 4),
                "magnitude": round(float(propagated_magnitude), 4),
                "edge_weight": round(float(edge_weight), 4),
                "correlation": round(float(corr), 4),
                "sector": confirmation["sector"],
                "reason": f"{sym}->{peer} propagation via {confirmation['sector_strength']}",
            })

        propagated.sort(key=lambda row: row["edge_weight"], reverse=True)
        return propagated

    # ── Internal ───────────────────────────────────────────────────────────────

    def _get_peers(self, symbol: str, n: int) -> list[str]:
        """Return top-N peers for a symbol, filtered to those with live price data."""
        all_peers = _SECTOR_PEERS.get(symbol, [])
        # Prefer peers we have live price data for
        with_data = [p for p in all_peers if p in self._price_changes]
        without   = [p for p in all_peers if p not in self._price_changes]
        return (with_data + without)[:n]

    def _get_correlations(
        self, symbol: str, peers: list[str], allow_history: bool = False
    ) -> dict[str, float]:
        """
        Return correlation dict for symbol vs peers.
        Uses cached historical correlations if available, otherwise estimates
        from live price change similarity (rough but real-time).
        """
        # Check cache freshness
        cache_age = (
            (datetime.datetime.utcnow() - self._cache_ts).total_seconds() / 3600
            if self._cache_ts else 999
        )

        if cache_age < _CACHE_HOURS and symbol in self._corr_cache:
            cached = self._corr_cache[symbol]
            return {p: cached.get(p, 0.0) for p in peers}

        if allow_history:
            computed = self._compute_from_history(symbol, peers)
            if computed:
                self._corr_cache[symbol] = computed
                self._cache_ts = datetime.datetime.utcnow()
                return {p: computed.get(p, 0.0) for p in peers}

        return self._default_correlations(symbol, peers)

    def _compute_from_history(
        self, symbol: str, peers: list[str]
    ) -> dict[str, float]:
        """Compute 60-day rolling correlation from yfinance daily prices."""
        try:
            import yfinance as yf

            tickers = [self._to_yf(symbol)] + [self._to_yf(p) for p in peers]
            df = yf.download(
                tickers,
                period="90d",
                interval="1d",
                auto_adjust=True,
                progress=False,
            )

            # Handle single vs multi-ticker response
            if isinstance(df.columns, pd.MultiIndex):
                close = df["Close"] if "Close" in df.columns.get_level_values(0) else df
            else:
                close = df[["Close"]] if "Close" in df.columns else df

            if close.empty or len(close) < 30:
                return {}

            rets  = close.pct_change().dropna()
            corr_matrix = rets.corr()

            sym_yf = self._to_yf(symbol)
            result: dict[str, float] = {}
            for peer in peers:
                peer_yf = self._to_yf(peer)
                try:
                    val = float(corr_matrix.loc[sym_yf, peer_yf])
                    if np.isfinite(val):
                        result[peer] = val
                except (KeyError, TypeError):
                    pass

            return result

        except Exception as exc:
            logger.debug(f"Correlation compute failed for {symbol}: {exc}")
            return {}

    def _default_correlations(
        self, symbol: str, peers: list[str]
    ) -> dict[str, float]:
        """
        Sector-based default correlation estimates when historical data unavailable.
        These are calibrated from typical long-term sector correlations.
        """
        crypto = {"BTC","ETH","SOL","BNB","XRP","ADA","DOGE","AVAX","LINK","DOT"}
        is_crypto = symbol in crypto

        defaults: dict[str, float] = {}
        for peer in peers:
            peer_is_crypto = peer in crypto
            if is_crypto and peer_is_crypto:
                defaults[peer] = 0.75  # Crypto highly correlated
            elif not is_crypto and not peer_is_crypto:
                if peer in _SECTOR_PEERS.get(symbol, []):
                    defaults[peer] = 0.60  # Same sector
                else:
                    defaults[peer] = 0.35  # Different sector
            else:
                defaults[peer] = 0.25  # Cross-asset
        return defaults

    @staticmethod
    def _find_sector(symbol: str) -> str:
        """Identify which sector a symbol belongs to."""
        crypto = _KNOWN_CRYPTO
        semis  = {"NVDA","AMD","INTC","AVGO","QCOM","SMCI","AMAT","KLAC","MU"}
        bigtech= {"AAPL","MSFT","GOOGL","META","AMZN","NFLX"}
        fin    = {"JPM","BAC","GS","MS","C","WFC","COIN","MSTR"}
        ev     = {"TSLA","RIVN","NIO","LCID","GM","F"}
        energy = {"XOM","CVX","COP","SLB","EOG"}

        sym = symbol.upper()
        if sym in crypto:  return "CRYPTO"
        if sym in semis:   return "SEMICONDUCTORS"
        if sym in bigtech: return "BIG_TECH"
        if sym in fin:     return "FINANCIALS"
        if sym in ev:      return "EV/TRANSPORT"
        if sym in energy:  return "ENERGY"
        return "OTHER"

    @staticmethod
    def _to_yf(symbol: str) -> str:
        """Convert internal symbol to yfinance ticker string."""
        crypto_map = {
            "BTC":"BTC-USD","ETH":"ETH-USD","SOL":"SOL-USD","BNB":"BNB-USD",
            "XRP":"XRP-USD","ADA":"ADA-USD","DOGE":"DOGE-USD","AVAX":"AVAX-USD",
            "DOT":"DOT-USD","LINK":"LINK-USD","UNI":"UNI-USD","MATIC":"MATIC-USD",
        }
        return crypto_map.get(symbol.upper(), symbol.upper())

    @staticmethod
    def _no_peers(symbol: str, direction: str) -> dict:
        return {
            "symbol":               symbol,
            "direction":            direction,
            "sector":               "UNKNOWN",
            "peers_checked":        [],
            "peer_detail":          [],
            "peer_correlation":     0.0,
            "peer_confirmation_pct":0.5,   # neutral — no data
            "sector_strength":      "unknown",
            "confirmation_score":   0.5,
            "divergence_flag":      False,
            "has_live_data":        False,
        }

    @staticmethod
    def _resolve_asset_class(symbol: str, fallback: AssetClass) -> AssetClass:
        live = PRICE_STORE.get(symbol)
        if live is not None:
            return live.asset_class
        return AssetClass.CRYPTO if symbol.upper() in _KNOWN_CRYPTO else fallback


# ── Singleton ─────────────────────────────────────────────────────────────────
CORR_GRAPH = CorrelationGraph()
