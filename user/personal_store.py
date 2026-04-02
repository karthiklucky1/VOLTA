"""
VOLTA Personal Store
─────────────────────
Per-user SQLite database storing:
  1. Conversation history  — last N queries + answers per user
  2. Explicit preferences  — diet type, skill level, language, goals
  3. Inferred facts        — things VOLTA learned about the user from their queries

This is completely separate from the VOLTA universal cache.
Universal cache = shared truth for everyone.
Personal store  = private context for one user.

The Context Injector reads from here before LLM generation.
The Store Decision layer writes to here after each response.

Storage: one shared SQLite DB with user_id as partition key.
         Scales to ~50,000 users before needing PostgreSQL.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from utils.logging import get_logger
from config import CONFIG

logger = get_logger("user.personal_store")

DB_PATH = getattr(CONFIG, "user_db_path", os.getenv("VOLTA_USER_DB", os.path.expanduser("~/.volta/data/volta_users.db")))

# How many past conversations to keep per user
MAX_HISTORY = 50


@dataclass
class ConversationEntry:
    user_id: str
    query: str
    answer: str
    fact_type: str
    query_path: str          # VOLTA / CODING / PERSONAL / CREATIVE / CONVERSATIONAL
    decision_state: str      # VERIFIED / UPDATED / COMMUNITY_VERIFIED etc
    should_remember: bool    # True = store in personal memory
    timestamp: float = field(default_factory=time.time)


@dataclass
class UserPreference:
    """An explicit or inferred preference about the user."""
    user_id: str
    key: str                 # e.g. "diet_type", "coding_language", "skill_level"
    value: str               # e.g. "vegetarian", "Python", "beginner"
    source: str              # "explicit" (user said it) or "inferred" (VOLTA detected)
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.time)


class PersonalStore:
    """
    Read/write interface for per-user personal memory.
    One instance shared across the pipeline; user_id partitions all queries.
    """

    def __init__(self, db_path: str = DB_PATH) -> None:
        self._db = db_path
        self._lock = threading.RLock()  # Serialize multi-step history writes and trims within one process.
        self._init_db()
        logger.debug(f"Personal store DB: {self._db}")

    # ------------------------------------------------------------------
    # Conversation history
    # ------------------------------------------------------------------

    def save_conversation(self, entry: ConversationEntry) -> None:
        """Save a conversation entry to the user's personal history."""
        if not entry.should_remember:
            return
        with self._lock:
            with self._conn() as conn:
                conn.execute("""
                    INSERT INTO conversations
                    (user_id, query, answer, fact_type, query_path,
                     decision_state, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    entry.user_id, entry.query, entry.answer,
                    entry.fact_type, entry.query_path,
                    entry.decision_state, entry.timestamp
                ))
            logger.debug(f"  Saved conversation for {entry.user_id[:8]}...")
            self._trim_history(entry.user_id)

    def get_recent_history(
        self, user_id: str, limit: int = 10, fact_type: Optional[str] = None
    ) -> List[ConversationEntry]:
        """Get recent conversations, optionally filtered by fact_type."""
        query = """
            SELECT user_id, query, answer, fact_type, query_path,
                   decision_state, timestamp
            FROM conversations
            WHERE user_id = ?
        """
        params: List[Any] = [user_id]

        if fact_type:
            query += " AND fact_type = ?"
            params.append(fact_type)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            ConversationEntry(
                user_id=r[0], query=r[1], answer=r[2],
                fact_type=r[3], query_path=r[4],
                decision_state=r[5], should_remember=True,
                timestamp=r[6]
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Preferences
    # ------------------------------------------------------------------

    def set_preference(self, pref: UserPreference) -> None:
        """Set or update a user preference (upsert by user_id + key)."""
        with self._lock:
            with self._conn() as conn:
                conn.execute("""
                    INSERT INTO preferences (user_id, key, value, source, confidence, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_id, key) DO UPDATE SET
                        value = excluded.value,
                        source = excluded.source,
                        confidence = excluded.confidence,
                        timestamp = excluded.timestamp
                """, (
                    pref.user_id, pref.key, pref.value,
                    pref.source, pref.confidence, pref.timestamp
                ))
        logger.debug(f"  Preference set: {pref.user_id[:8]} [{pref.key}={pref.value}]")

    def get_preferences(self, user_id: str) -> Dict[str, str]:
        """Return all preferences as a flat dict {key: value}."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT key, value FROM preferences WHERE user_id = ?",
                (user_id,)
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    def get_preference(self, user_id: str, key: str) -> Optional[str]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT value FROM preferences WHERE user_id = ? AND key = ?",
                (user_id, key)
            ).fetchone()
        return row[0] if row else None

    def get_preference_source(self, user_id: str, key: str) -> Optional[str]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT source FROM preferences WHERE user_id = ? AND key = ?",
                (user_id, key)
            ).fetchone()
        return row[0] if row else None

    def get_bool_preference(self, user_id: str, key: str) -> bool:
        value = self.get_preference(user_id, key)
        if value is None:
            return False
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    def get_list_preference(self, user_id: str, key: str) -> List[str]:
        value = self.get_preference(user_id, key)
        if not value:
            return []
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                # Keep ordering stable so the first preferred source remains the strongest preference.
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
        return [item.strip() for item in value.split(",") if item.strip()]

    # ------------------------------------------------------------------
    # Context summary (used by Context Injector)
    # ------------------------------------------------------------------

    def get_context_summary(self, user_id: str, current_fact_type: str) -> str:
        """
        Build a short context string to inject into the LLM prompt.
        Pulls recent relevant history + key preferences.
        """
        prefs = self.get_preferences(user_id)
        history = self.get_recent_history(user_id, limit=5, fact_type=current_fact_type)

        parts = []

        # Add relevant preferences
        if prefs:
            pref_lines = []
            if "diet_type" in prefs:
                pref_lines.append(f"diet: {prefs['diet_type']}")
            if "health_goal" in prefs:
                pref_lines.append(f"health goal: {prefs['health_goal']}")
            if "coding_language" in prefs:
                pref_lines.append(f"preferred language: {prefs['coding_language']}")
            if "skill_level" in prefs:
                pref_lines.append(f"skill level: {prefs['skill_level']}")
            if "health_condition" in prefs:
                pref_lines.append(f"health condition: {prefs['health_condition']}")
            if "strict_mode" in prefs:
                pref_lines.append(f"strict verification: {prefs['strict_mode']}")
            if "preferred_sources" in prefs:
                pref_lines.append(f"preferred sources: {prefs['preferred_sources']}")
            if "response_style" in prefs:
                pref_lines.append(f"response style: {prefs['response_style']}")
            if pref_lines:
                parts.append("User context: " + ", ".join(pref_lines))

        # Add recent relevant conversations
        if history:
            parts.append("Recent relevant questions from this user:")
            for h in history[:3]:
                parts.append(f"  Q: {h.query[:80]}")
                parts.append(f"  A: {h.answer[:120]}")

        return "\n".join(parts) if parts else ""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _trim_history(self, user_id: str) -> None:
        """Keep only the last MAX_HISTORY entries per user."""
        with self._conn() as conn:
            conn.execute("""
                DELETE FROM conversations
                WHERE user_id = ?
                AND id NOT IN (
                    SELECT id FROM conversations
                    WHERE user_id = ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                )
            """, (user_id, user_id, MAX_HISTORY))

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db, timeout=30.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA wal_autocheckpoint = 100")
        return conn

    def _init_db(self) -> None:
        os.makedirs(os.path.dirname(self._db) if os.path.dirname(self._db) else ".", exist_ok=True)
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id        TEXT NOT NULL,
                    query          TEXT,
                    answer         TEXT,
                    fact_type      TEXT,
                    query_path     TEXT,
                    decision_state TEXT,
                    timestamp      REAL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_conv_user_time
                ON conversations(user_id, timestamp DESC)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS preferences (
                    user_id    TEXT NOT NULL,
                    key        TEXT NOT NULL,
                    value      TEXT,
                    source     TEXT DEFAULT 'inferred',
                    confidence REAL DEFAULT 1.0,
                    timestamp  REAL,
                    PRIMARY KEY (user_id, key)
                )
            """)
