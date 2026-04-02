"""
VOLTA User Identity Layer
──────────────────────────
Every request in VOLTA carries a user_id. This module manages that identity.

Design:
  - Anonymous by default — no login required to start
  - user_id is a UUID generated on first use, stored in the client (cookie/localStorage)
  - Server side stores nothing PII — just the UUID and preferences they explicitly share
  - Optional upgrade path: attach email/name later without changing the UUID

Usage:
    from user.identity import UserIdentity
    uid = UserIdentity.get_or_create("uuid-from-client-cookie")
    uid = UserIdentity.new()   # fresh anonymous user
"""

from __future__ import annotations

import uuid
import time
import json
import os
import sqlite3
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional

from utils.logging import get_logger
from config import CONFIG

logger = get_logger("user.identity")

# Path resolved centrally in config.py — honours VOLTA_DATA_DIR env var
DB_PATH = getattr(CONFIG, "user_db_path", os.getenv("VOLTA_USER_DB", os.path.expanduser("~/.volta/data/volta_users.db")))


@dataclass
class UserProfile:
    user_id: str
    created_at: float         = field(default_factory=time.time)
    last_seen: float          = field(default_factory=time.time)
    display_name: str         = ""       # optional, user can set later
    email: str                = ""       # optional, for rewards payout
    coins: int                = 0
    total_votes: int          = 0
    total_queries: int        = 0
    preferred_language: str   = "en"
    is_anonymous: bool        = True


class UserIdentityLayer:
    """
    Manages user identity. Call get_or_create() with the UUID from the
    client cookie/header. Returns a UserProfile every time.
    """

    def __init__(self, db_path: str = DB_PATH) -> None:
        self._db = db_path
        self._lock = threading.RLock()  # Serialize create/update flows that span multiple SQL statements.
        self._init_db()
        logger.debug(f"User identity DB: {self._db}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_or_create(self, user_id: Optional[str] = None) -> UserProfile:
        """
        Get existing user or create a new anonymous one.
        Pass user_id from client cookie. Pass None to create fresh user.
        """
        with self._lock:
            if not user_id:
                return self._create_new()

            existing = self._fetch(user_id)
            if existing:
                self._touch(user_id)   # update last_seen
                return existing

            # ID provided but not in DB — create with that ID
            return self._create_new(user_id=user_id)

    def update_profile(self, user_id: str, **kwargs) -> UserProfile:
        """Update display_name, email, preferred_language etc."""
        allowed = {"display_name", "email", "preferred_language"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return self._fetch(user_id)

        fields = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [user_id]
        with self._lock:
            with self._conn() as conn:
                conn.execute(
                    f"UPDATE users SET {fields}, is_anonymous = 0 WHERE user_id = ?",
                    values
                )
        logger.debug(f"  Profile updated for {user_id[:8]}...")
        return self._fetch(user_id)

    def increment_queries(self, user_id: str) -> None:
        with self._lock:
            if not self._fetch(user_id):
                self._create_new(user_id=user_id)  # Vote-only / API-only callers can arrive before a normal query creates the user row.
            with self._conn() as conn:
                conn.execute(
                    "UPDATE users SET total_queries = total_queries + 1, last_seen = ? WHERE user_id = ?",
                    (time.time(), user_id)
                )

    def add_coins(self, user_id: str, amount: int, reason: str = "") -> int:
        """Add coins and return new total."""
        with self._lock:
            if not self._fetch(user_id):
                self._create_new(user_id=user_id)  # Reward flows can reference fresh voter IDs that have never gone through get_or_create().
            with self._conn() as conn:
                conn.execute(
                    "UPDATE users SET coins = coins + ? WHERE user_id = ?",
                    (amount, user_id)
                )
            profile = self._fetch(user_id)
            total = profile.coins if profile else 0
        logger.debug(f"  +{amount} coins to {user_id[:8]}... ({reason}) → total={total}")
        return total

    def get_coins(self, user_id: str) -> int:
        profile = self._fetch(user_id)
        return profile.coins if profile else 0

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _create_new(self, user_id: Optional[str] = None) -> UserProfile:
        uid = user_id or str(uuid.uuid4())
        profile = UserProfile(user_id=uid)
        with self._conn() as conn:
            conn.execute("""
                INSERT OR IGNORE INTO users
                (user_id, created_at, last_seen, display_name, email,
                 coins, total_votes, total_queries, preferred_language, is_anonymous)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                profile.user_id, profile.created_at, profile.last_seen,
                profile.display_name, profile.email, profile.coins,
                profile.total_votes, profile.total_queries,
                profile.preferred_language, int(profile.is_anonymous)
            ))
        logger.debug(f"  New user created: {uid[:8]}...")
        return profile

    def _fetch(self, user_id: str) -> Optional[UserProfile]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
        if not row:
            return None
        return UserProfile(
            user_id=row[0], created_at=row[1], last_seen=row[2],
            display_name=row[3], email=row[4], coins=row[5],
            total_votes=row[6], total_queries=row[7],
            preferred_language=row[8], is_anonymous=bool(row[9])
        )

    def _touch(self, user_id: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE users SET last_seen = ? WHERE user_id = ?",
                (time.time(), user_id)
            )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")  # WAL reduces writer contention under concurrent traffic.
        conn.execute("PRAGMA busy_timeout = 5000")  # Wait for busy locks instead of failing fast.
        return conn

    def _init_db(self) -> None:
        os.makedirs(os.path.dirname(self._db) if os.path.dirname(self._db) else ".", exist_ok=True)
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id          TEXT PRIMARY KEY,
                    created_at       REAL,
                    last_seen        REAL,
                    display_name     TEXT DEFAULT '',
                    email            TEXT DEFAULT '',
                    coins            INTEGER DEFAULT 0,
                    total_votes      INTEGER DEFAULT 0,
                    total_queries    INTEGER DEFAULT 0,
                    preferred_language TEXT DEFAULT 'en',
                    is_anonymous     INTEGER DEFAULT 1
                )
            """)
