"""
Drift Store
───────────
Append-only log of answer changes for the same canonical query.
"""

from __future__ import annotations

import json
import os
import threading

from utils.logging import get_logger
from utils.models import DriftRecord

logger = get_logger("utils.drift_store")

# Default rotation threshold: 50 MB.  Override via constructor.
_DEFAULT_MAX_BYTES = 50 * 1024 * 1024


class DriftStore:
    def __init__(self, path: str, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        self._path = path
        self._max_bytes = max_bytes
        self._lock = threading.RLock()  # Serialize JSONL drift events so answer-change records stay intact.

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
            logger.info(f"Drift store rotated: {self._path} → {rotated}")
        except FileNotFoundError:
            pass  # File does not exist yet — nothing to rotate.
        except OSError as exc:
            logger.warning(f"Drift store rotation failed: {exc}")

    def log(self, record: DriftRecord) -> None:
        try:
            entry = {
                "timestamp": record.timestamp,
                "query": record.query,
                "canonical_query": record.canonical_query,
                "old_answer": record.old_answer,
                "new_answer": record.new_answer,
                "old_source": record.old_source,
                "new_source": record.new_source,
                "fact_type": record.fact_type,
            }
            with self._lock:
                self._rotate_if_needed()
                with open(self._path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
            logger.info(
                f"Drift logged: {record.canonical_query!r} "
                f"{record.old_source!r} -> {record.new_source!r}"
            )
        except Exception as exc:
            logger.warning(f"Drift store write failed: {exc}")

    def read_all(self) -> list[dict]:
        rows: list[dict] = []
        try:
            with self._lock:
                with open(self._path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            rows.append(json.loads(line))
        except FileNotFoundError:
            return rows
        except Exception as exc:
            logger.warning(f"Drift store read failed: {exc}")
        return rows
