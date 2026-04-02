"""
VOLTA Coins and Rewards System
────────────────────────────────
Users earn coins for contributing value to the community.
Coins accumulate and unlock rewards at milestones.

Coin earning events:
  VOTE_CAST           +5    — cast any vote on a coding/advice answer
  VOTE_WITH_NOTE      +10   — vote with a detailed note attached
  FIRST_VOTE          +20   — first vote on a brand new answer (pioneer bonus)
  VOTE_HELPED_VERIFY  +50   — your vote helped push answer to COMMUNITY_VERIFIED
  CORRECTION_ACCEPTED +100  — you submitted a correction that got accepted
  DAILY_STREAK        +15   — asked at least 1 query every day for 7 days

Reward milestones:
  100  coins  → "Contributor" badge
  500  coins  → Extended API access (higher rate limits)
  1000 coins  → "Verified Member" badge + priority support
  5000 coins  → Reward payout eligibility (UPI/PayPal)

All coin events are logged to an append-only ledger for auditability.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

from user.identity import UserIdentityLayer
from utils.logging import get_logger
from config import CONFIG

logger = get_logger("user.coins")

DB_PATH = getattr(CONFIG, "user_db_path", os.getenv("VOLTA_USER_DB", os.path.expanduser("~/.volta/data/volta_users.db")))


# Coin amounts per event
COIN_EVENTS = {
    "VOTE_CAST":           5,
    "VOTE_WITH_NOTE":     10,
    "FIRST_VOTE":         20,
    "VOTE_HELPED_VERIFY": 50,
    "CORRECTION_ACCEPTED":100,
    "DAILY_STREAK":        15,
}

# Reward milestone thresholds
REWARD_MILESTONES = {
    100:  "🏅 Contributor",
    500:  "⚡ Extended Access",
    1000: "✅ Verified Member",
    5000: "💰 Reward Eligible",
}


@dataclass
class CoinEvent:
    user_id: str
    event_type: str
    amount: int
    new_total: int
    note: str = ""
    timestamp: float = field(default_factory=time.time)


class CoinsLayer:
    """
    Manages coin earning, balance tracking, and milestone rewards.
    Works alongside UserIdentityLayer which stores the actual balance.
    """

    def __init__(self, identity_layer: UserIdentityLayer) -> None:
        self._identity = identity_layer
        self._lock = threading.RLock()  # Keep balance updates and ledger writes aligned under concurrent rewards.
        self._init_ledger()

    # ------------------------------------------------------------------
    # Earn coins
    # ------------------------------------------------------------------

    def award(
        self,
        user_id: str,
        event_type: str,
        note: str = "",
        custom_amount: Optional[int] = None,
    ) -> CoinEvent:
        """
        Award coins for an event. Returns the CoinEvent with new total.
        """
        with self._lock:
            amount = custom_amount or COIN_EVENTS.get(event_type, 0)
            if amount == 0:
                logger.warning(f"  Unknown coin event: {event_type}")

            new_total = self._identity.add_coins(user_id, amount, reason=event_type)

            event = CoinEvent(
                user_id    = user_id,
                event_type = event_type,
                amount     = amount,
                new_total  = new_total,
                note       = note,
            )
            self._log_event(event)

            # Check milestone
            milestone = self._check_milestone(new_total - amount, new_total)
            if milestone:
                logger.debug(f"  🎉 Milestone reached: {milestone} for {user_id[:8]}...")

            logger.debug(
                f"  +{amount} coins ({event_type}) → "
                f"{user_id[:8]}... total={new_total}"
            )
            return event

    def award_for_vote(
        self,
        user_id: str,
        note: str = "",
        is_first_vote: bool = False,
        helped_verify: bool = False,
    ) -> int:
        """Convenience method — awards correct coins for a community vote."""
        total_coins = 0

        # Base vote award
        event_type = "VOTE_WITH_NOTE" if note else "VOTE_CAST"
        ev = self.award(user_id, event_type, note=note)
        total_coins += ev.amount

        # Pioneer bonus
        if is_first_vote:
            ev = self.award(user_id, "FIRST_VOTE", note="First vote on this answer")
            total_coins += ev.amount

        # Verification bonus
        if helped_verify:
            ev = self.award(user_id, "VOTE_HELPED_VERIFY",
                          note="Vote pushed answer to COMMUNITY_VERIFIED")
            total_coins += ev.amount

        return total_coins

    # ------------------------------------------------------------------
    # Balance and milestones
    # ------------------------------------------------------------------

    def get_balance(self, user_id: str) -> int:
        return self._identity.get_coins(user_id)

    def get_badge(self, user_id: str) -> str:
        """Return the highest milestone badge earned."""
        balance = self.get_balance(user_id)
        badge = ""
        for threshold, name in sorted(REWARD_MILESTONES.items()):
            if balance >= threshold:
                badge = name
        return badge or "🌱 New Member"

    def get_history(self, user_id: str, limit: int = 20) -> List[CoinEvent]:
        """Return recent coin earning history."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT user_id, event_type, amount, new_total, note, timestamp
                FROM coin_ledger
                WHERE user_id = ?
                ORDER BY timestamp DESC LIMIT ?
            """, (user_id, limit)).fetchall()
        return [
            CoinEvent(
                user_id=r[0], event_type=r[1], amount=r[2],
                new_total=r[3], note=r[4], timestamp=r[5]
            )
            for r in rows
        ]

    def get_leaderboard(self, limit: int = 10) -> List[dict]:
        """Top users by coins — for community leaderboard display."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT u.user_id, u.display_name, u.coins, u.total_votes
                FROM users u
                ORDER BY u.coins DESC
                LIMIT ?
            """, (limit,)).fetchall()
        return [
            {
                "rank": i + 1,
                "user_id": r[0][:8] + "...",
                "name": r[1] or "Anonymous",
                "coins": r[2],
                "votes": r[3],
                "badge": self.get_badge(r[0]),
            }
            for i, r in enumerate(rows)
        ]

    # ------------------------------------------------------------------
    # Milestone detection
    # ------------------------------------------------------------------

    def _check_milestone(self, old_total: int, new_total: int) -> Optional[str]:
        """Check if a milestone was crossed between old and new total."""
        for threshold, name in REWARD_MILESTONES.items():
            if old_total < threshold <= new_total:
                return name
        return None

    # ------------------------------------------------------------------
    # Storage helpers
    # ------------------------------------------------------------------

    def _log_event(self, event: CoinEvent) -> None:
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO coin_ledger
                (user_id, event_type, amount, new_total, note, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                event.user_id, event.event_type, event.amount,
                event.new_total, event.note, event.timestamp
            ))

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA wal_autocheckpoint = 100")
        return conn

    def _init_ledger(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS coin_ledger (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id    TEXT NOT NULL,
                    event_type TEXT,
                    amount     INTEGER,
                    new_total  INTEGER,
                    note       TEXT DEFAULT '',
                    timestamp  REAL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_ledger_user
                ON coin_ledger(user_id, timestamp DESC)
            """)
