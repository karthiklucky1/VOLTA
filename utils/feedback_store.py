"""
Feedback Store
──────────────
Append-only log of pipeline outcomes.  Users CANNOT directly overwrite
cached facts through this interface — it is purely observational.

Used for:
  • Offline analysis of correction rates per fact_type
  • Monitoring model drift over time
  • Identifying query categories where verification frequently fires

Format: newline-delimited JSON (JSONL)
"""

from __future__ import annotations

import json
import os
import threading

from utils.models import FeedbackRecord
from utils.logging import get_logger

logger = get_logger("utils.feedback_store")

# Default rotation threshold: 50 MB.  Override via constructor.
_DEFAULT_MAX_BYTES = 50 * 1024 * 1024


class FeedbackStore:

    def __init__(self, path: str, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        self._path = path
        self._max_bytes = max_bytes
        self._lock = threading.RLock()  # Serialize JSONL appends so concurrent writes do not interleave.

    def _rotate_if_needed(self) -> None:
        """Rename the active file to <path>.1 when it exceeds max_bytes.
        Must be called while self._lock is held."""
        try:
            if os.path.getsize(self._path) < self._max_bytes:
                return
            rotated = self._path + ".1"
            if os.path.exists(rotated):
                os.remove(rotated)
            os.rename(self._path, rotated)
            logger.info(f"Feedback store rotated: {self._path} → {rotated}")
        except FileNotFoundError:
            pass  # File does not exist yet — nothing to rotate.
        except OSError as exc:
            logger.warning(f"Feedback store rotation failed: {exc}")

    def log(self, record: FeedbackRecord) -> None:
        """Append one record to the JSONL file.  Never raises."""
        try:
            entry = {
                "timestamp":      record.timestamp,
                "query":          record.query,
                "canonical_query": record.canonical_query,
                "user_id":        record.user_id,
                "draft_answer":   record.draft_answer,
                "verified_answer": record.verified_answer,
                "was_corrected":  record.was_corrected,
                "decision_state": record.decision_state,
                "source":         record.source,
                "agent_id":       record.agent_id,
                "user_feedback":  record.user_feedback,
                "feedback_note":  record.feedback_note,
            }
            with self._lock:
                self._rotate_if_needed()
                with open(self._path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
            logger.debug(
                f"Feedback logged: corrected={record.was_corrected}  "
                f"state={record.decision_state}"
            )
        except Exception as exc:
            logger.warning(f"Feedback store write failed: {exc}")

    def read_all(self) -> list:
        """Read all feedback records (for analysis / monitoring)."""
        records = []
        try:
            with self._lock:
                with open(self._path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            records.append(json.loads(line))
        except FileNotFoundError:
            pass
        except Exception as exc:
            logger.warning(f"Feedback store read failed: {exc}")
        return records

    def find_latest(self, query: str, user_id: str = "") -> dict | None:
        """Return the latest feedback record for this query, optionally scoped to one user."""
        query_key = query.strip().lower()
        latest: dict | None = None
        for record in self.read_all():
            record_query = (record.get("canonical_query") or record.get("query") or "").strip().lower()
            if record_query != query_key:
                continue
            if user_id and record.get("user_id") not in {"", user_id}:
                continue
            if latest is None or record.get("timestamp", 0) >= latest.get("timestamp", 0):
                latest = record
        return latest
