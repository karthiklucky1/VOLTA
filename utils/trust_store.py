"""
Adaptive Trust Store
────────────────────
Persists source- and agent-level correctness outcomes so VOLTA can
learn which evidence providers stay reliable over time.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from contextlib import contextmanager

from config import CONFIG
from utils.logging import get_logger

logger = get_logger("utils.trust_store")

# Whitelists prevent accidental SQL injection if these values ever come from
# a refactored call-site that passes user-controlled data.
_VALID_TABLES: frozenset[str] = frozenset({"agent_trust", "source_trust"})
_VALID_COLUMNS: frozenset[str] = frozenset({"positive", "negative"})


class AdaptiveTrustStore:
    def __init__(self, db_path: str | None = None) -> None:
        self._db = db_path or CONFIG.trust_store_path
        self._lock = threading.RLock()  # Serialize trust updates so repeated feedback does not race.
        self._init_db()

    def effective_agent_trust(self, agent_id: str, base_trust: float) -> float:
        return self._effective_trust(
            table="agent_trust",
            key=agent_id.upper(),
            base_trust=base_trust,
            max_adjustment=CONFIG.learning.max_agent_trust_adjustment,
        )

    def effective_source_trust(self, source: str, base_trust: float) -> float:
        return self._effective_trust(
            table="source_trust",
            key=self._normalise_source(source),
            base_trust=base_trust,
            max_adjustment=CONFIG.learning.max_source_trust_adjustment,
        )

    def observe_agent(self, agent_id: str, correct: bool, weight: float = 1.0) -> None:
        self._observe("agent_trust", agent_id.upper(), correct, weight)

    def observe_source(self, source: str, correct: bool, weight: float = 1.0) -> None:
        self._observe("source_trust", self._normalise_source(source), correct, weight)

    def source_snapshot(self) -> list[dict]:
        return self._snapshot("source_trust")

    def agent_snapshot(self) -> list[dict]:
        return self._snapshot("agent_trust")

    def _effective_trust(
        self,
        table: str,
        key: str,
        base_trust: float,
        max_adjustment: float,
    ) -> float:
        if not key:
            return base_trust
        if table not in _VALID_TABLES:
            logger.error(f"Trust store: invalid table {table!r} — returning base trust")
            return base_trust

        with self._conn() as conn:
            row = conn.execute(
                f"SELECT positive, negative FROM {table} WHERE key = ?",
                (key,),
            ).fetchone()

        if not row:
            return base_trust

        positive, negative = float(row[0]), float(row[1])
        total = positive + negative
        if total <= 0:
            return base_trust

        posterior = (positive + 2.0) / (total + 4.0)  # Beta prior keeps early samples conservative.
        confidence = min(1.0, total / max(CONFIG.learning.trust_min_samples, 1))
        adjustment = ((posterior * 2.0) - 1.0) * max_adjustment * confidence
        return min(0.99, max(0.05, base_trust + adjustment))

    def _observe(self, table: str, key: str, correct: bool, weight: float) -> None:
        if not key or weight <= 0:
            return
        column = "positive" if correct else "negative"
        if table not in _VALID_TABLES or column not in _VALID_COLUMNS:
            logger.error(f"Trust store: invalid table/column ({table!r}, {column!r}) — ignoring observation")
            return

        with self._lock:
            with self._conn() as conn:
                conn.execute(
                    f"""
                    INSERT INTO {table} (key, positive, negative, updated_at)
                    VALUES (?, 0, 0, ?)
                    ON CONFLICT(key) DO NOTHING
                    """,
                    (key, time.time()),
                )
                conn.execute(
                    f"""
                    UPDATE {table}
                    SET {column} = {column} + ?, updated_at = ?
                    WHERE key = ?
                    """,
                    (weight, time.time(), key),
                )
        logger.debug(
            f"Trust observed: table={table} key={key!r} "
            f"correct={correct} weight={weight:.2f}"
        )

    def _snapshot(self, table: str) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT key, positive, negative, updated_at FROM {table} ORDER BY updated_at DESC"
            ).fetchall()
        return [
            {
                "key": row[0],
                "positive": row[1],
                "negative": row[2],
                "updated_at": row[3],
            }
            for row in rows
        ]

    @staticmethod
    def _normalise_source(source: str) -> str:
        head = source.split("—", 1)[0].split("(", 1)[0].strip().lower()
        return " ".join(head.split())

    @contextmanager
    def _conn(self):
        """
        Context manager that opens a SQLite connection, yields it inside a
        transaction, commits on clean exit, rolls back on exception, and
        always closes the connection — preventing file-descriptor leaks.
        Previously `sqlite3.Connection.__exit__` only committed/rolled back
        but never closed the connection, causing a leak under load.
        """
        conn = sqlite3.connect(self._db, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")   # WAL keeps reads available while trust updates stream in.
        conn.execute("PRAGMA busy_timeout = 5000") # Wait briefly on contention instead of dropping feedback.
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()  # Always close — this is the fix for the connection leak.

    def _init_db(self) -> None:
        os.makedirs(os.path.dirname(self._db) if os.path.dirname(self._db) else ".", exist_ok=True)
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS source_trust (
                    key TEXT PRIMARY KEY,
                    positive REAL DEFAULT 0,
                    negative REAL DEFAULT 0,
                    updated_at REAL DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_trust (
                    key TEXT PRIMARY KEY,
                    positive REAL DEFAULT 0,
                    negative REAL DEFAULT 0,
                    updated_at REAL DEFAULT 0
                )
            """)
