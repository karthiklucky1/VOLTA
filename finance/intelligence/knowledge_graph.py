"""
Knowledge Graph
───────────────
Stores historical (event_type, asset) → outcome relationships.
When a new event fires, VOLTA checks: "Last N times this event type
fired for this asset, what happened to the price in the next 1h/24h/168h?"

This gives VOLTA a base rate prior that anchors the prediction engine.

Storage: SQLite (no external dependency, runs on your laptop).
Later upgrade path: Neo4j for graph queries, TimescaleDB for time series.

Schema:
  event_outcomes  — historical event → outcome records
  base_rates      — aggregated stats per (event_type, asset_class, horizon)
"""

from __future__ import annotations

import datetime
import json
import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from ..models import AssetClass, EventType
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.knowledge_graph")


@dataclass
class HistoricalOutcome:
    """Record of what happened after an event fired."""
    outcome_id:     str
    symbol:         str
    asset_class:    str
    event_type:     str
    horizon_hours:  int
    actual_move_pct: float       # e.g. -2.1 means price fell 2.1%
    was_correct:    bool         # did the predicted direction match?
    source_tier:    int
    event_date:     str          # ISO date string
    created_at:     str


@dataclass
class BaseRate:
    """Aggregated stats for (event_type, asset_class, horizon)."""
    event_type:         str
    asset_class:        str
    horizon_hours:      int
    sample_count:       int
    mean_move_pct:      float
    up_frequency:       float   # fraction of events where price went up
    down_frequency:     float
    mean_abs_move_pct:  float   # average magnitude regardless of direction
    last_updated:       str


class KnowledgeGraph:
    """
    SQLite-backed historical outcome store.
    Provides base rates for the prediction engine.
    """

    def __init__(self, db_path: Optional[str] = None):
        self._db_path = db_path or FINANCE_CONFIG.db_path
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_defaults()

    # ── DB setup ──────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS event_outcomes (
                    outcome_id      TEXT PRIMARY KEY,
                    symbol          TEXT NOT NULL,
                    asset_class     TEXT NOT NULL,
                    event_type      TEXT NOT NULL,
                    horizon_hours   INTEGER NOT NULL,
                    actual_move_pct REAL NOT NULL,
                    was_correct     INTEGER NOT NULL,
                    source_tier     INTEGER NOT NULL,
                    event_date      TEXT NOT NULL,
                    created_at      TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_eo_event
                    ON event_outcomes(event_type, asset_class, horizon_hours);
                CREATE INDEX IF NOT EXISTS idx_eo_symbol
                    ON event_outcomes(symbol, horizon_hours);

                CREATE TABLE IF NOT EXISTS base_rates (
                    event_type          TEXT NOT NULL,
                    asset_class         TEXT NOT NULL,
                    horizon_hours       INTEGER NOT NULL,
                    sample_count        INTEGER NOT NULL,
                    mean_move_pct       REAL NOT NULL,
                    up_frequency        REAL NOT NULL,
                    down_frequency      REAL NOT NULL,
                    mean_abs_move_pct   REAL NOT NULL,
                    last_updated        TEXT NOT NULL,
                    PRIMARY KEY (event_type, asset_class, horizon_hours)
                );

                CREATE TABLE IF NOT EXISTS signal_log (
                    signal_id       TEXT PRIMARY KEY,
                    symbol          TEXT NOT NULL,
                    asset_class     TEXT NOT NULL,
                    horizon_hours   INTEGER NOT NULL,
                    bias            TEXT NOT NULL,
                    up_prob         REAL,
                    down_prob       REAL,
                    confidence      REAL,
                    expected_move   REAL,
                    created_at      TEXT NOT NULL,
                    state           TEXT NOT NULL DEFAULT 'pending',
                    actual_move_pct REAL,
                    was_correct     INTEGER,
                    reconciled_at   TEXT,
                    drivers_json    TEXT
                );
            """)

    def _seed_defaults(self) -> None:
        """
        Seed with historically-derived base rates so the system has
        priors from day one (before it has seen its own predictions).
        All figures are approximate historical averages — they will be
        updated by the reconciler as real predictions accumulate.
        """
        defaults = [
            # (event_type, asset_class, horizon_h, mean_move%, up_freq, dn_freq, abs_move%)
            (EventType.EARNINGS_BEAT,       AssetClass.STOCK,  24, +2.5, 0.68, 0.32, 3.2),
            (EventType.EARNINGS_MISS,       AssetClass.STOCK,  24, -3.1, 0.28, 0.72, 3.8),
            (EventType.GUIDANCE_RAISE,      AssetClass.STOCK,  24, +2.0, 0.65, 0.35, 2.6),
            (EventType.GUIDANCE_CUT,        AssetClass.STOCK,  24, -3.5, 0.22, 0.78, 4.2),
            (EventType.REGULATORY_APPROVE,  AssetClass.STOCK,  24, +4.0, 0.72, 0.28, 5.1),
            (EventType.REGULATORY_REJECT,   AssetClass.STOCK,  24, -5.2, 0.20, 0.80, 6.0),
            (EventType.ETF_APPROVAL,        AssetClass.CRYPTO, 24, +8.0, 0.78, 0.22, 9.5),
            (EventType.ETF_FILING,          AssetClass.CRYPTO, 24, +3.0, 0.61, 0.39, 4.0),
            (EventType.HACK_EXPLOIT,        AssetClass.CRYPTO, 24,-12.0, 0.10, 0.90,13.0),
            (EventType.HACK_EXPLOIT,        AssetClass.STOCK,  24, -8.0, 0.15, 0.85, 9.0),
            (EventType.LAYOFFS,             AssetClass.STOCK,  24, -1.5, 0.40, 0.60, 2.5),
            (EventType.BUYBACK,             AssetClass.STOCK,  24, +1.8, 0.62, 0.38, 2.2),
            (EventType.DILUTION,            AssetClass.STOCK,  24, -4.0, 0.18, 0.82, 4.8),
            (EventType.MACRO_SHOCK,         AssetClass.STOCK,  24, -1.8, 0.38, 0.62, 2.8),
            (EventType.MACRO_SHOCK,         AssetClass.CRYPTO, 24, -2.5, 0.35, 0.65, 3.5),
            (EventType.WHALE_MOVEMENT,      AssetClass.CRYPTO, 24, -1.5, 0.35, 0.65, 2.5),
            (EventType.MANAGEMENT_CHANGE,   AssetClass.STOCK,  24, -2.0, 0.35, 0.65, 3.0),
            (EventType.PRICE_CUT,           AssetClass.STOCK,  24, -1.8, 0.40, 0.60, 2.5),
            (EventType.PARTNERSHIP,         AssetClass.STOCK,  24, +1.2, 0.58, 0.42, 1.8),
            (EventType.VISUAL_PATTERN,      AssetClass.STOCK,   1, +0.7, 0.58, 0.42, 1.1),
            (EventType.VISUAL_PATTERN,      AssetClass.STOCK,  24, +1.4, 0.61, 0.39, 2.1),
            (EventType.VISUAL_PATTERN,      AssetClass.STOCK, 168, +2.3, 0.60, 0.40, 3.6),
            (EventType.VISUAL_PATTERN,      AssetClass.CRYPTO,  1, +1.1, 0.57, 0.43, 1.8),
            (EventType.VISUAL_PATTERN,      AssetClass.CRYPTO, 24, +2.4, 0.60, 0.40, 3.9),
            (EventType.VISUAL_PATTERN,      AssetClass.CRYPTO,168, +5.0, 0.59, 0.41, 7.0),
            (EventType.GENERAL_NEWS,        AssetClass.STOCK,  24,  0.0, 0.50, 0.50, 1.0),
            (EventType.GENERAL_NEWS,        AssetClass.CRYPTO, 24,  0.0, 0.50, 0.50, 1.5),
            # 1-hour base rates
            (EventType.EARNINGS_BEAT,       AssetClass.STOCK,   1, +1.2, 0.65, 0.35, 1.8),
            (EventType.EARNINGS_MISS,       AssetClass.STOCK,   1, -1.5, 0.25, 0.75, 2.0),
            (EventType.HACK_EXPLOIT,        AssetClass.CRYPTO,  1, -6.0, 0.08, 0.92, 7.0),
            (EventType.ETF_APPROVAL,        AssetClass.CRYPTO,  1, +4.0, 0.75, 0.25, 5.0),
            (EventType.MACRO_SHOCK,         AssetClass.STOCK,   1, -0.8, 0.38, 0.62, 1.2),
            # 1-week base rates
            (EventType.EARNINGS_BEAT,       AssetClass.STOCK, 168, +3.5, 0.64, 0.36, 4.5),
            (EventType.EARNINGS_MISS,       AssetClass.STOCK, 168, -4.0, 0.25, 0.75, 5.0),
            (EventType.ETF_APPROVAL,        AssetClass.CRYPTO,168,+15.0, 0.72, 0.28,17.0),
            (EventType.HACK_EXPLOIT,        AssetClass.CRYPTO,168,-20.0, 0.12, 0.88,22.0),
        ]
        with self._conn() as conn:
            for row in defaults:
                etype, aclass, h, mean, up_f, dn_f, abs_m = row
                conn.execute("""
                    INSERT OR IGNORE INTO base_rates
                        (event_type, asset_class, horizon_hours,
                         sample_count, mean_move_pct, up_frequency,
                         down_frequency, mean_abs_move_pct, last_updated)
                    VALUES (?,?,?, 50,?,?,?, ?,?)
                """, (
                    etype.value, aclass.value, h,
                    mean, up_f, dn_f, abs_m,
                    datetime.datetime.utcnow().isoformat(),
                ))

    # ── Public API ────────────────────────────────────────────────────────

    def get_base_rate(
        self,
        event_type: EventType,
        asset_class: AssetClass,
        horizon_hours: int,
    ) -> Optional[BaseRate]:
        """Look up historical base rate for this (event, asset, horizon) combination."""
        with self._conn() as conn:
            row = conn.execute("""
                SELECT * FROM base_rates
                WHERE event_type=? AND asset_class=? AND horizon_hours=?
            """, (event_type.value, asset_class.value, horizon_hours)).fetchone()
        if not row:
            return None
        return BaseRate(*row)

    def record_outcome(self, outcome: HistoricalOutcome) -> None:
        """Store a verified outcome (called by the reconciler)."""
        with self._conn() as conn:
            d = asdict(outcome)
            conn.execute("""
                INSERT OR REPLACE INTO event_outcomes
                    (outcome_id, symbol, asset_class, event_type, horizon_hours,
                     actual_move_pct, was_correct, source_tier, event_date, created_at)
                VALUES (:outcome_id,:symbol,:asset_class,:event_type,:horizon_hours,
                        :actual_move_pct,:was_correct,:source_tier,:event_date,:created_at)
            """, d)
        self._update_base_rate(
            outcome.event_type, outcome.asset_class, outcome.horizon_hours
        )

    def log_signal(self, signal_dict: dict) -> None:
        """Store a prediction signal for later reconciliation."""
        with self._conn() as conn:
            conn.execute("""
                INSERT OR IGNORE INTO signal_log
                    (signal_id, symbol, asset_class, horizon_hours, bias,
                     up_prob, down_prob, confidence, expected_move,
                     created_at, state, drivers_json)
                VALUES (:signal_id,:symbol,:asset_class,:horizon_hours,:bias,
                        :up_prob,:down_prob,:confidence,:expected_move,
                        :created_at,:state,:drivers_json)
            """, signal_dict)

    def get_pending_signals(self, older_than_hours: int = 1) -> list[dict]:
        """Return signals whose horizon has passed and need reconciliation."""
        cutoff = (
            datetime.datetime.utcnow() - datetime.timedelta(hours=older_than_hours)
        ).isoformat()
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT * FROM signal_log
                WHERE state='pending' AND created_at <= ?
            """, (cutoff,)).fetchall()
        return [dict(r) for r in rows]

    def mark_reconciled(self, signal_id: str, actual_move: float, correct: bool) -> None:
        """Update signal record with actual outcome."""
        with self._conn() as conn:
            conn.execute("""
                UPDATE signal_log
                SET actual_move_pct=?, was_correct=?, reconciled_at=?, state='reconciled'
                WHERE signal_id=?
            """, (
                actual_move,
                int(correct),
                datetime.datetime.utcnow().isoformat(),
                signal_id,
            ))

    def get_accuracy_report(self, last_n_days: int = 30) -> dict:
        """Return accuracy stats for the last N days."""
        cutoff = (
            datetime.datetime.utcnow() - datetime.timedelta(days=last_n_days)
        ).isoformat()
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT horizon_hours, asset_class,
                       COUNT(*) as total,
                       SUM(was_correct) as correct,
                       AVG(ABS(actual_move_pct)) as avg_move
                FROM signal_log
                WHERE state='reconciled' AND created_at >= ?
                GROUP BY horizon_hours, asset_class
            """, (cutoff,)).fetchall()
        return {
            f"{r['horizon_hours']}h_{r['asset_class']}": {
                "total":    r["total"],
                "accuracy": round(r["correct"] / r["total"] * 100, 1) if r["total"] else 0,
                "avg_move_pct": round(r["avg_move"] or 0, 2),
            }
            for r in rows
        }

    # ── Private helpers ───────────────────────────────────────────────────

    def _update_base_rate(self, event_type: str, asset_class: str, horizon: int) -> None:
        """Recalculate base rate from all recorded outcomes."""
        with self._conn() as conn:
            stats = conn.execute("""
                SELECT COUNT(*) as n,
                       AVG(actual_move_pct) as mean,
                       AVG(CASE WHEN actual_move_pct > 0 THEN 1 ELSE 0 END) as up_f,
                       AVG(CASE WHEN actual_move_pct < 0 THEN 1 ELSE 0 END) as dn_f,
                       AVG(ABS(actual_move_pct)) as abs_mean
                FROM event_outcomes
                WHERE event_type=? AND asset_class=? AND horizon_hours=?
            """, (event_type, asset_class, horizon)).fetchone()
            if stats["n"] < 5:   # not enough data yet
                return
            conn.execute("""
                INSERT OR REPLACE INTO base_rates
                    (event_type, asset_class, horizon_hours,
                     sample_count, mean_move_pct, up_frequency,
                     down_frequency, mean_abs_move_pct, last_updated)
                VALUES (?,?,?, ?,?,?,?,?, ?)
            """, (
                event_type, asset_class, horizon,
                stats["n"], stats["mean"], stats["up_f"],
                stats["dn_f"], stats["abs_mean"],
                datetime.datetime.utcnow().isoformat(),
            ))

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
KNOWLEDGE_GRAPH = KnowledgeGraph()
