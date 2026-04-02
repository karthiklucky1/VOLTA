"""
VOLTA Community Verification Layer
────────────────────────────────────
Handles community voting on coding answers and personal advice.

How it works:
  1. When a CODING or PERSONAL query gets an LLM answer, it is registered
     here with state COMMUNITY_PENDING.
  2. Users vote: worked=True or worked=False.
  3. Thresholds determine state transitions:
       1+ votes               → COMMUNITY_PENDING   (visible, awaiting more)
       3+ votes, ratio ≥ 60%  → SOFT_VERIFIED
       5+ votes, ratio ≥ 60%  → COMMUNITY_VERIFIED  → cached for 30 days
       any votes, ratio < 40% → CONFLICTING         → system asks LLM to retry
  4. Community verified answers are written to VOLTA's cache with long TTL.

Storage: append-only JSONL file (same pattern as FeedbackStore).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Dict, List, Optional

from utils.models import CommunityRecord, CommunityVote, DecisionState
from utils.logging import get_logger
from config import CONFIG

logger = get_logger("community.verification")


def _hash(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()[:16]


class CommunityVerificationLayer:
    """
    Manages community votes and state transitions for coding/personal answers.
    Thread-safe via simple file append; reads reconstruct state each time.
    """

    def __init__(self) -> None:
        self._store_path = CONFIG.community.store_path
        self._lock = threading.RLock()  # Keep read-modify-append sequences atomic within the process.
        os.makedirs(os.path.dirname(self._store_path), exist_ok=True)
        if not os.path.exists(self._store_path):
            open(self._store_path, "w").close()
        logger.debug(f"Community store: {self._store_path}")

    # ------------------------------------------------------------------
    # Register a new answer (called when pipeline first generates answer)
    # ------------------------------------------------------------------

    def register(self, query: str, answer: str) -> CommunityRecord:
        """Register an answer for community voting. Returns current record."""
        with self._lock:
            q_hash = _hash(query)
            a_hash = _hash(answer)

            existing = self.get_record(q_hash)
            if existing and existing.answer_hash == a_hash:
                logger.debug(f"  Answer already registered: q={q_hash}")
                return existing

            record = CommunityRecord(
                query_hash   = q_hash,
                answer_hash  = a_hash,
                answer_text  = answer,
                state        = DecisionState.COMMUNITY_PENDING.value,
            )
            self._append_record(record)
            logger.debug(f"  Registered new answer for community voting: q={q_hash}")
            return record

    # ------------------------------------------------------------------
    # Record a user vote
    # ------------------------------------------------------------------

    def vote(
        self,
        query: str,
        answer: str,
        worked: bool,
        note: str = "",
        user_id: str = "",
    ) -> tuple:
        """
        Record a user vote and return (CommunityRecord, already_voted: bool).

        Rate limit: one vote per user per answer.
        If the user already voted, the existing record is returned unchanged
        and already_voted=True so the caller can skip coin rewards.
        """
        with self._lock:
            q_hash = _hash(query)
            a_hash = _hash(answer)

            # ── Rate limit check ─────────────────────────────────────────────
            # Block by answer_hash across ALL queries — so slightly rephrased
            # versions of the same question can't be used to cast extra votes.
            if user_id:
                _, existing_votes = self._load_all()
                for votes_for_query in existing_votes.values():
                    for v in votes_for_query:
                        if v.user_id == user_id and v.answer_hash == a_hash:
                            logger.info(
                                f"  Vote rejected — user {user_id[:8]}... already voted on "
                                f"answer {a_hash} (via q={q_hash})"
                            )
                            record = self.get_record(q_hash)
                            return record, True   # (record, already_voted)

            vote = CommunityVote(
                query_hash  = q_hash,
                answer_hash = a_hash,
                worked      = worked,
                user_note   = note,
                user_id     = user_id,
            )
            self._append_vote(vote)
            logger.debug(f"  Vote recorded: q={q_hash} worked={worked} user={user_id[:8] if user_id else 'anon'}...")

            record = self._recompute_state(q_hash, a_hash, answer)
            return record, False   # (record, already_voted)

    # ------------------------------------------------------------------
    # Get current record
    # ------------------------------------------------------------------

    def get_record(self, query_hash: str) -> Optional[CommunityRecord]:
        """Read store and return latest record for this query hash."""
        with self._lock:
            records, votes = self._load_all()
            if query_hash not in records:
                return None
            rec = records[query_hash]
            rec_votes = votes.get(query_hash, [])
            return self._apply_votes(rec, rec_votes)

    def get_record_by_query(self, query: str) -> Optional[CommunityRecord]:
        return self.get_record(_hash(query))

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _recompute_state(
        self, q_hash: str, a_hash: str, answer_text: str
    ) -> CommunityRecord:
        records, votes = self._load_all()
        all_votes = [v for v in votes.get(q_hash, []) if v.answer_hash == a_hash]

        worked_count = sum(1 for v in all_votes if v.worked)
        failed_count = sum(1 for v in all_votes if not v.worked)
        total        = worked_count + failed_count
        ratio        = worked_count / total if total > 0 else 0.0

        cfg = CONFIG.community

        if total == 0:
            state = DecisionState.COMMUNITY_PENDING.value
        elif ratio < cfg.conflict_ratio:
            state = DecisionState.CONFLICTING.value
        elif total >= cfg.verified_votes and ratio >= 0.60:
            state = DecisionState.COMMUNITY_VERIFIED.value
        elif total >= cfg.soft_verified_votes and ratio >= 0.60:
            state = "SOFT_VERIFIED"
        else:
            state = DecisionState.COMMUNITY_PENDING.value

        record = CommunityRecord(
            query_hash   = q_hash,
            answer_hash  = a_hash,
            answer_text  = answer_text,
            worked_count = worked_count,
            failed_count = failed_count,
            state        = state,
        )
        self._append_record(record)

        logger.debug(
            f"  State → {state}  "
            f"(worked={worked_count}, failed={failed_count}, ratio={ratio:.2f})"
        )
        return record

    def _apply_votes(
        self, record: CommunityRecord, votes: List[CommunityVote]
    ) -> CommunityRecord:
        worked = sum(1 for v in votes if v.worked)
        failed = sum(1 for v in votes if not v.worked)
        record.worked_count = worked
        record.failed_count = failed
        return record

    # ------------------------------------------------------------------
    # Badge display helper
    # ------------------------------------------------------------------

    @staticmethod
    def badge_for(record: CommunityRecord) -> str:
        total = record.total_votes
        state = record.state
        if state == DecisionState.COMMUNITY_VERIFIED.value:
            return f"✅ COMMUNITY VERIFIED — {total} users confirmed this works"
        elif state == "SOFT_VERIFIED":
            return f"🔶 SOFT VERIFIED — {total} users tested, looks good"
        elif state == DecisionState.CONFLICTING.value:
            return f"⚡ CONFLICTING — {record.failed_count}/{total} users say it didn't work"
        else:
            return f"⏳ COMMUNITY PENDING — {total} vote(s) so far"

    # ------------------------------------------------------------------
    # Storage helpers
    # ------------------------------------------------------------------

    def _append_record(self, record: CommunityRecord) -> None:
        entry = {
            "type":         "record",
            "query_hash":   record.query_hash,
            "answer_hash":  record.answer_hash,
            "answer_text":  record.answer_text,
            "worked_count": record.worked_count,
            "failed_count": record.failed_count,
            "state":        record.state,
            "timestamp":    time.time(),
        }
        with open(self._store_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _append_vote(self, vote: CommunityVote) -> None:
        entry = {
            "type":        "vote",
            "query_hash":  vote.query_hash,
            "answer_hash": vote.answer_hash,
            "worked":      vote.worked,
            "user_note":   vote.user_note,
            "user_id":     vote.user_id,
            "timestamp":   vote.timestamp,
        }
        with open(self._store_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _load_all(self):
        records: Dict[str, CommunityRecord] = {}
        votes:   Dict[str, List[CommunityVote]] = {}

        if not os.path.exists(self._store_path):
            return records, votes

        with open(self._store_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    if entry["type"] == "record":
                        q = entry["query_hash"]
                        records[q] = CommunityRecord(
                            query_hash   = q,
                            answer_hash  = entry["answer_hash"],
                            answer_text  = entry["answer_text"],
                            worked_count = entry.get("worked_count", 0),
                            failed_count = entry.get("failed_count", 0),
                            state        = entry["state"],
                        )
                    elif entry["type"] == "vote":
                        q = entry["query_hash"]
                        if q not in votes:
                            votes[q] = []
                        votes[q].append(CommunityVote(
                            query_hash  = q,
                            answer_hash = entry["answer_hash"],
                            worked      = entry["worked"],
                            user_note   = entry.get("user_note", ""),
                            user_id     = entry.get("user_id", ""),
                            timestamp   = entry["timestamp"],
                        ))
                except (json.JSONDecodeError, KeyError):
                    continue

        return records, votes
