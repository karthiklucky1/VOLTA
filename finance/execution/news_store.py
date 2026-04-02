"""
News Store
──────────
In-memory ring buffer of the most recent RawEvent news articles.
Updated by all collectors; read by the /api/news dashboard endpoint.
"""

from __future__ import annotations

from collections import deque
from typing import Any

_MAX_ITEMS = 300


class NewsStore:
    def __init__(self) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=_MAX_ITEMS)
        self._seen: set[str] = set()

    def add(self, event_id: str, source: str, source_tier: int,
            title: str, url: str, sentiment: float, timestamp: str) -> None:
        if event_id in self._seen:
            return
        self._seen.add(event_id)
        self._items.appendleft({
            "event_id":    event_id,
            "source":      source,
            "source_tier": source_tier,
            "title":       title,
            "url":         url,
            "sentiment":   round(sentiment, 3),
            "timestamp":   timestamp,
        })

    def get_recent(self, limit: int = 60) -> list[dict[str, Any]]:
        return list(self._items)[:limit]

    def __len__(self) -> int:
        return len(self._items)


NEWS_STORE = NewsStore()
