"""
Paper Ledger
────────────
Simulates trades as if they were executed with real money.
Tracks P&L, win rate, Sharpe ratio, and maximum drawdown.

This is VOLTA's "proof of concept" mode — run this for 30+ days
before considering live execution. If the paper portfolio doesn't beat
a simple buy-and-hold benchmark, live trading will fare worse.

All paper trades are stored in SQLite via KnowledgeGraph's DB.
"""

from __future__ import annotations

import datetime
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from ..models import AssetClass, PaperTrade, PredictionSignal, SignalBias
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.paper_ledger")

# Starting paper portfolio value in USD
_STARTING_CAPITAL = 10_000.0


class PaperLedger:
    """
    Records paper trades and tracks portfolio performance.
    """

    def __init__(self, db_path: Optional[str] = None):
        self._db_path = db_path or FINANCE_CONFIG.db_path
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ── DB setup ──────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS paper_trades (
                    trade_id        TEXT PRIMARY KEY,
                    signal_id       TEXT NOT NULL,
                    symbol          TEXT NOT NULL,
                    asset_class     TEXT NOT NULL,
                    direction       TEXT NOT NULL,
                    entry_price     REAL NOT NULL,
                    position_size   REAL NOT NULL,
                    entry_time      TEXT NOT NULL,
                    exit_price      REAL,
                    exit_time       TEXT,
                    pnl_usd         REAL,
                    pnl_pct         REAL,
                    exit_reason     TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    snapshot_id     TEXT PRIMARY KEY,
                    timestamp       TEXT NOT NULL,
                    total_value     REAL NOT NULL,
                    cash            REAL NOT NULL,
                    open_positions  INTEGER NOT NULL,
                    daily_pnl       REAL NOT NULL,
                    total_pnl       REAL NOT NULL
                );
            """)

    # ── Open trade ────────────────────────────────────────────────────────

    def open_trade(
        self,
        signal: PredictionSignal,
        current_price: float,
        portfolio_value: float = _STARTING_CAPITAL,
    ) -> Optional[PaperTrade]:
        """Open a paper trade from a signal."""
        if current_price <= 0:
            return None

        existing = self.get_trade_by_signal(signal.signal_id)
        if existing and existing.exit_price is None:
            return existing

        # Position sizing: max % of portfolio per trade
        max_pos = portfolio_value * FINANCE_CONFIG.max_position_pct
        # Scale by confidence — more confident = bigger (but capped)
        pos_size = max_pos * signal.confidence
        pos_size = round(pos_size, 2)

        direction = "long" if signal.bias == SignalBias.BULLISH else "short"

        trade = PaperTrade(
            trade_id      = f"pt_{uuid.uuid4().hex[:12]}",
            signal_id     = signal.signal_id,
            symbol        = signal.symbol,
            asset_class   = signal.asset_class,
            direction     = direction,
            entry_price   = current_price,
            position_size = pos_size,
            entry_time    = datetime.datetime.utcnow(),
        )
        self._save_trade(trade)
        logger.info(
            f"Paper trade OPEN: {signal.symbol} {direction.upper()} "
            f"@ ${current_price:.4f}  size=${pos_size:.2f}"
        )
        return trade

    # ── Close trade ───────────────────────────────────────────────────────

    def close_trade(
        self,
        trade_id: str,
        exit_price: float,
        reason: str = "horizon",
    ) -> Optional[PaperTrade]:
        """Close a paper trade and record P&L."""
        trade = self._load_trade(trade_id)
        if not trade or trade.exit_price is not None:
            return None

        pnl_pct = (
            ((exit_price - trade.entry_price) / trade.entry_price * 100)
            if trade.direction == "long"
            else ((trade.entry_price - exit_price) / trade.entry_price * 100)
        )
        # Subtract simulated trading cost
        pnl_pct -= 0.15  # 0.15% round-trip cost
        pnl_usd = trade.position_size * pnl_pct / 100

        trade.exit_price  = exit_price
        trade.exit_time   = datetime.datetime.utcnow()
        trade.pnl_pct     = round(pnl_pct, 4)
        trade.pnl_usd     = round(pnl_usd, 2)
        trade.exit_reason = reason

        self._update_trade(trade)
        logger.info(
            f"Paper trade CLOSE: {trade.symbol} {trade.direction.upper()} "
            f"P&L={pnl_pct:+.2f}% (${pnl_usd:+.2f})"
        )
        return trade

    # ── Portfolio stats ───────────────────────────────────────────────────

    def portfolio_summary(self, current_prices: Optional[dict[str, float]] = None) -> dict:
        """Return portfolio performance statistics with realized and unrealized P&L."""
        with self._conn() as conn:
            closed = conn.execute("""
                SELECT * FROM paper_trades WHERE exit_price IS NOT NULL
                ORDER BY exit_time
            """).fetchall()
            open_rows = conn.execute("""
                SELECT * FROM paper_trades WHERE exit_price IS NULL
                ORDER BY entry_time DESC
            """).fetchall()

        trades = [dict(r) for r in closed]
        current_prices = current_prices or {}

        unrealized_pnl_usd = 0.0
        valued_open_positions = 0
        for row in open_rows:
            trade = dict(row)
            current_price = current_prices.get(str(trade["symbol"]).upper())
            if current_price is None or current_price <= 0:
                continue
            valued_open_positions += 1
            if trade["direction"] == "long":
                pnl_pct = ((current_price - trade["entry_price"]) / trade["entry_price"] * 100)
            else:
                pnl_pct = ((trade["entry_price"] - current_price) / trade["entry_price"] * 100)
            pnl_pct -= 0.15
            unrealized_pnl_usd += trade["position_size"] * pnl_pct / 100

        if not trades:
            return {
                "total_trades":   0,
                "win_rate_pct":   0,
                "realized_pnl_usd": 0,
                "realized_pnl_pct": 0,
                "unrealized_pnl_usd": round(unrealized_pnl_usd, 2),
                "unrealized_pnl_pct": round(unrealized_pnl_usd / _STARTING_CAPITAL * 100, 2),
                "total_pnl_usd":  round(unrealized_pnl_usd, 2),
                "total_pnl_pct":  round(unrealized_pnl_usd / _STARTING_CAPITAL * 100, 2),
                "avg_win_pct":    0,
                "avg_loss_pct":   0,
                "profit_factor":  0,
                "open_positions": len(open_rows),
                "valued_open_positions": valued_open_positions,
                "sharpe":         0,
            }

        pnls = [t["pnl_pct"] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        realized_pnl_usd = sum(t["pnl_usd"] for t in trades)
        realized_pnl_pct = realized_pnl_usd / _STARTING_CAPITAL * 100
        total_pnl_usd = realized_pnl_usd + unrealized_pnl_usd
        total_pnl_pct = total_pnl_usd / _STARTING_CAPITAL * 100

        gross_profit = sum(p for p in pnls if p > 0)
        gross_loss   = abs(sum(p for p in pnls if p < 0)) or 1.0
        profit_factor = gross_profit / gross_loss

        # Sharpe ratio (annualized, assuming daily trades)
        import statistics
        std_pnl = statistics.stdev(pnls) if len(pnls) > 1 else 1.0
        avg_pnl = statistics.mean(pnls)
        sharpe  = (avg_pnl / std_pnl * (252 ** 0.5)) if std_pnl > 0 else 0.0

        return {
            "total_trades":   len(trades),
            "win_rate_pct":   round(len(wins) / len(trades) * 100, 1),
            "realized_pnl_usd": round(realized_pnl_usd, 2),
            "realized_pnl_pct": round(realized_pnl_pct, 2),
            "unrealized_pnl_usd": round(unrealized_pnl_usd, 2),
            "unrealized_pnl_pct": round(unrealized_pnl_usd / _STARTING_CAPITAL * 100, 2),
            "total_pnl_usd":  round(total_pnl_usd, 2),
            "total_pnl_pct":  round(total_pnl_pct, 2),
            "avg_win_pct":    round(sum(wins) / len(wins), 3) if wins else 0,
            "avg_loss_pct":   round(sum(losses) / len(losses), 3) if losses else 0,
            "profit_factor":  round(profit_factor, 2),
            "open_positions": len(open_rows),
            "valued_open_positions": valued_open_positions,
            "sharpe":         round(sharpe, 2),
        }

    def get_open_trades(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT * FROM paper_trades WHERE exit_price IS NULL
                ORDER BY entry_time DESC
            """).fetchall()
        return [dict(r) for r in rows]

    def get_recent_trades(self, limit: int = 20) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT * FROM paper_trades
                ORDER BY entry_time DESC LIMIT ?
            """, (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get_trade_by_signal(self, signal_id: str) -> Optional[PaperTrade]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM paper_trades WHERE signal_id=? ORDER BY entry_time DESC LIMIT 1",
                (signal_id,),
            ).fetchone()
        if not row:
            return None
        r = dict(row)
        return PaperTrade(
            trade_id      = r["trade_id"],
            signal_id     = r["signal_id"],
            symbol        = r["symbol"],
            asset_class   = AssetClass(r["asset_class"]),
            direction     = r["direction"],
            entry_price   = r["entry_price"],
            position_size = r["position_size"],
            entry_time    = datetime.datetime.fromisoformat(r["entry_time"]),
            exit_price    = r["exit_price"],
            exit_time     = (
                datetime.datetime.fromisoformat(r["exit_time"])
                if r["exit_time"] else None
            ),
            pnl_usd       = r["pnl_usd"],
            pnl_pct       = r["pnl_pct"],
            exit_reason   = r["exit_reason"] or "",
        )

    # ── DB helpers ────────────────────────────────────────────────────────

    def _save_trade(self, t: PaperTrade) -> None:
        with self._conn() as conn:
            conn.execute("""
                INSERT OR IGNORE INTO paper_trades
                    (trade_id, signal_id, symbol, asset_class, direction,
                     entry_price, position_size, entry_time)
                VALUES (?,?,?,?,?, ?,?,?)
            """, (
                t.trade_id, t.signal_id, t.symbol, t.asset_class.value,
                t.direction, t.entry_price, t.position_size,
                t.entry_time.isoformat(),
            ))

    def _update_trade(self, t: PaperTrade) -> None:
        with self._conn() as conn:
            conn.execute("""
                UPDATE paper_trades
                SET exit_price=?, exit_time=?, pnl_usd=?, pnl_pct=?, exit_reason=?
                WHERE trade_id=?
            """, (
                t.exit_price, t.exit_time.isoformat() if t.exit_time else None,
                t.pnl_usd, t.pnl_pct, t.exit_reason, t.trade_id,
            ))

    def _load_trade(self, trade_id: str) -> Optional[PaperTrade]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM paper_trades WHERE trade_id=?", (trade_id,)
            ).fetchone()
        if not row:
            return None
        r = dict(row)
        return PaperTrade(
            trade_id      = r["trade_id"],
            signal_id     = r["signal_id"],
            symbol        = r["symbol"],
            asset_class   = AssetClass(r["asset_class"]),
            direction     = r["direction"],
            entry_price   = r["entry_price"],
            position_size = r["position_size"],
            entry_time    = datetime.datetime.fromisoformat(r["entry_time"]),
        )

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


# Module-level singleton
PAPER_LEDGER = PaperLedger()
