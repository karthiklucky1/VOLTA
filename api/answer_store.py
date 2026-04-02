"""
Persistent answer state store
─────────────────────────────
SQLite-backed minimal event log for draft/checking/final answer states.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any, Optional


class AnswerStateStore:
    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS answers (
                    answer_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    answer_state TEXT NOT NULL,
                    response_mode TEXT NOT NULL,
                    state_detail TEXT NOT NULL,
                    publish_policy TEXT NOT NULL,
                    verification_mode TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    trust_score REAL NOT NULL DEFAULT 0.0,
                    fact_type TEXT NOT NULL DEFAULT '',
                    relation_type TEXT NOT NULL DEFAULT '',
                    reasoning TEXT NOT NULL DEFAULT '',
                    recommendation TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    error_text TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS answer_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    answer_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                )
                """
            )

    def create_answer(
        self,
        *,
        answer_id: str,
        query: str,
        user_id: str,
        answer_state: str,
        response_mode: str,
        state_detail: str,
        publish_policy: str,
        verification_mode: str,
        answer: str,
        trust_score: float = 0.0,
        fact_type: str = "",
        relation_type: str = "",
        reasoning: str = "",
        recommendation: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        payload = json.dumps(metadata or {})
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO answers (
                    answer_id, query, user_id, answer_state, response_mode, state_detail,
                    publish_policy, verification_mode, answer, trust_score, fact_type,
                    relation_type, reasoning, recommendation, metadata_json, error_text,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?)
                """,
                (
                    answer_id,
                    query,
                    user_id,
                    answer_state,
                    response_mode,
                    state_detail,
                    publish_policy,
                    verification_mode,
                    answer,
                    trust_score,
                    fact_type,
                    relation_type,
                    reasoning,
                    recommendation,
                    payload,
                    now,
                    now,
                ),
            )

    def update_answer(self, answer_id: str, **fields: Any) -> None:
        if not fields:
            return
        assignments = []
        values = []
        for key, value in fields.items():
            if key == "metadata":
                key = "metadata_json"
                value = json.dumps(value or {})
            assignments.append(f"{key} = ?")
            values.append(value)
        assignments.append("updated_at = ?")
        values.append(time.time())
        values.append(answer_id)
        sql = f"UPDATE answers SET {', '.join(assignments)} WHERE answer_id = ?"
        with self._lock, self._conn:
            self._conn.execute(sql, values)

    def append_event(
        self,
        answer_id: str,
        event_type: str,
        payload: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO answer_events (answer_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (answer_id, event_type, json.dumps(payload or {}), time.time()),
            )

    def get_answer(self, answer_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM answers WHERE answer_id = ?",
                (answer_id,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        try:
            data["metadata"] = json.loads(data.pop("metadata_json", "{}"))
        except Exception:
            data["metadata"] = {}
        return data

    def get_events(self, answer_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_type, payload_json, created_at
                FROM answer_events
                WHERE answer_id = ?
                ORDER BY id ASC
                """,
                (answer_id,),
            ).fetchall()
        events = []
        for row in rows:
            payload = {}
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except Exception:
                payload = {}
            events.append(
                {
                    "event_type": row["event_type"],
                    "payload": payload,
                    "created_at": row["created_at"],
                }
            )
        return events
