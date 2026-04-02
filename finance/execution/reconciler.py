"""
Reconciler — The Self-Improvement Engine
────────────────────────────────────────
Runs periodically (every hour) to:

  1. Find signals whose horizon has passed
  2. Fetch the actual price at the horizon close
  3. Compare predicted direction vs actual direction
  4. Record the outcome to the KnowledgeGraph
  5. Update base rates (which the prediction engine uses next time)
  6. Compute accuracy stats by event type / asset class / horizon

This is what makes VOLTA smarter every day.
The system literally grades itself and adjusts its weights automatically.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import uuid
from typing import Optional

import requests

from ..intelligence.conformal_predictor import CONFORMAL
from ..intelligence.knowledge_graph import KNOWLEDGE_GRAPH, HistoricalOutcome
from ..execution.paper_ledger import PAPER_LEDGER
from ..models import AssetClass
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.reconciler")

# Price fetch URL for crypto (CoinGecko)
_COINGECKO_PRICE = "https://api.coingecko.com/api/v3/simple/price"
# Price fetch URL for stocks (Alpaca or Alpha Vantage)


class Reconciler:
    """
    Runs as a background task. Every hour, it reconciles pending signals
    with actual market outcomes and feeds results back to the KnowledgeGraph.
    """

    def __init__(self):
        self._price_cache: dict[str, float] = {}

    # ── Main loop ─────────────────────────────────────────────────────────

    async def start(self) -> None:
        logger.info("Reconciler starting…")
        while True:
            try:
                await asyncio.sleep(3600)   # run every hour
                await self._run_reconciliation()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(f"Reconciler error: {exc}")

    async def run_now(self) -> dict:
        """Force reconciliation immediately (for testing / manual trigger)."""
        return await self._run_reconciliation()

    # ── Core reconciliation ───────────────────────────────────────────────

    async def _run_reconciliation(self) -> dict:
        results = {"checked": 0, "reconciled": 0, "correct": 0}

        # Get signals whose horizon has passed
        pending = KNOWLEDGE_GRAPH.get_pending_signals(older_than_hours=1)
        results["checked"] = len(pending)

        if not pending:
            logger.debug("Reconciler: no signals to reconcile")
            return results

        loop = asyncio.get_event_loop()

        for signal_dict in pending:
            signal_id     = signal_dict["signal_id"]
            symbol        = signal_dict["symbol"]
            asset_class   = AssetClass(signal_dict["asset_class"])
            horizon_h     = signal_dict["horizon_hours"]
            created_at_s  = signal_dict["created_at"]
            predicted_bias = signal_dict["bias"]

            # Check if enough time has passed for this horizon
            try:
                created_at = datetime.datetime.fromisoformat(created_at_s)
            except Exception:
                continue
            age_hours = (datetime.datetime.utcnow() - created_at).total_seconds() / 3600
            if age_hours < horizon_h:
                continue

            # Fetch current price
            current_price = await loop.run_in_executor(
                None, self._get_current_price, symbol, asset_class
            )
            if current_price is None or current_price <= 0:
                continue

            # We need the entry price — fetch from paper ledger
            entry_price = self._get_entry_price_from_ledger(signal_id)
            if entry_price is None or entry_price <= 0:
                # Use knowledge graph signal log (no entry price stored)
                # We can't compute actual move without entry price — skip
                # In production: store entry price snapshot at signal creation
                continue

            actual_move_pct = (current_price - entry_price) / entry_price * 100

            # Was the direction correct?
            if predicted_bias == "bullish":
                was_correct = actual_move_pct > 0
            elif predicted_bias == "bearish":
                was_correct = actual_move_pct < 0
            else:
                was_correct = abs(actual_move_pct) < 1.0  # neutral = small move

            # Record to KnowledgeGraph
            KNOWLEDGE_GRAPH.mark_reconciled(signal_id, actual_move_pct, was_correct)
            if predicted_bias == "bullish":
                predicted_prob = float(signal_dict.get("up_prob") or 0.5)
            elif predicted_bias == "bearish":
                predicted_prob = float(signal_dict.get("down_prob") or 0.5)
            else:
                predicted_prob = float(signal_dict.get("confidence") or 0.5)
            CONFORMAL.record_outcome(
                signal_id=signal_id,
                horizon_hours=horizon_h,
                predicted_prob=predicted_prob,
                predicted_move=float(signal_dict.get("expected_move") or 0.0),
                was_correct=was_correct,
                actual_move=actual_move_pct,
            )

            # Also record as HistoricalOutcome for base rate updates
            outcome = HistoricalOutcome(
                outcome_id       = f"out_{uuid.uuid4().hex[:12]}",
                symbol           = symbol,
                asset_class      = asset_class.value,
                event_type       = "general_news",   # best available without event linkage
                horizon_hours    = horizon_h,
                actual_move_pct  = round(actual_move_pct, 3),
                was_correct      = was_correct,
                source_tier      = 2,
                event_date       = created_at_s[:10],
                created_at       = datetime.datetime.utcnow().isoformat(),
            )
            KNOWLEDGE_GRAPH.record_outcome(outcome)

            trade = PAPER_LEDGER.get_trade_by_signal(signal_id)
            if trade and trade.exit_price is None:
                closed = PAPER_LEDGER.close_trade(trade.trade_id, current_price, reason="horizon")
                if closed and closed.pnl_usd is not None:
                    from ..execution.broker import BROKER
                    BROKER.record_pnl(float(closed.pnl_usd))

            results["reconciled"] += 1
            if was_correct:
                results["correct"] += 1

            logger.info(
                f"Reconciled {signal_id}: {symbol} {predicted_bias} "
                f"→ actual {actual_move_pct:+.2f}%  "
                f"{'✓ CORRECT' if was_correct else '✗ WRONG'}"
            )

        if results["reconciled"]:
            acc = results["correct"] / results["reconciled"] * 100
            logger.info(
                f"Reconciliation complete: {results['reconciled']} signals, "
                f"accuracy {acc:.1f}%"
            )

        return results

    # ── Price fetching ─────────────────────────────────────────────────────

    def _get_current_price(self, symbol: str, asset_class: AssetClass) -> Optional[float]:
        """Fetch current market price for reconciliation."""
        try:
            if asset_class == AssetClass.CRYPTO:
                return self._crypto_price(symbol)
            else:
                return self._stock_price(symbol)
        except Exception as exc:
            logger.warning(f"Price fetch failed for {symbol}: {exc}")
            return None

    def _crypto_price(self, symbol: str) -> Optional[float]:
        # Map common symbols to CoinGecko IDs
        _CG_ID_MAP = {
            "BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana",
            "BNB": "binancecoin", "XRP": "ripple", "ADA": "cardano",
            "AVAX": "avalanche-2", "DOT": "polkadot", "LINK": "chainlink",
            "DOGE": "dogecoin", "MATIC": "matic-network", "LTC": "litecoin",
        }
        cg_id = _CG_ID_MAP.get(symbol, symbol.lower())
        params = {"ids": cg_id, "vs_currencies": "usd"}
        if FINANCE_CONFIG.coingecko_key:
            params["x_cg_demo_api_key"] = FINANCE_CONFIG.coingecko_key
        resp = requests.get(_COINGECKO_PRICE, params=params, timeout=8)
        data = resp.json()
        price = data.get(cg_id, {}).get("usd")
        return float(price) if price else None

    def _stock_price(self, symbol: str) -> Optional[float]:
        """Fetch stock price via Alpaca or Alpha Vantage."""
        if FINANCE_CONFIG.has_alpaca():
            try:
                headers = {
                    "APCA-API-KEY-ID":     FINANCE_CONFIG.alpaca_key,
                    "APCA-API-SECRET-KEY": FINANCE_CONFIG.alpaca_secret,
                }
                resp = requests.get(
                    f"https://data.alpaca.markets/v2/stocks/{symbol}/trades/latest",
                    headers=headers,
                    timeout=8,
                )
                if resp.status_code == 200:
                    return float(resp.json().get("trade", {}).get("p", 0))
            except Exception:
                pass

        if FINANCE_CONFIG.alpha_vantage_key:
            try:
                resp = requests.get(
                    "https://www.alphavantage.co/query",
                    params={
                        "function": "GLOBAL_QUOTE",
                        "symbol":   symbol,
                        "apikey":   FINANCE_CONFIG.alpha_vantage_key,
                    },
                    timeout=8,
                )
                price = resp.json().get("Global Quote", {}).get("05. price")
                return float(price) if price else None
            except Exception:
                pass
        return None

    def _get_entry_price_from_ledger(self, signal_id: str) -> Optional[float]:
        """Get the entry price recorded when the paper trade was opened."""
        trades = PAPER_LEDGER.get_recent_trades(limit=200)
        for t in trades:
            if t.get("signal_id") == signal_id:
                return t.get("entry_price")
        return None

    # ── Accuracy reporting ────────────────────────────────────────────────

    def get_accuracy_report(self, last_n_days: int = 30) -> dict:
        return KNOWLEDGE_GRAPH.get_accuracy_report(last_n_days)


# Module-level singleton
RECONCILER = Reconciler()
