"""
VOLTA Observability Hooks
─────────────────────────
Lightweight in-process counters, timings, and gauges for production debugging.

This is intentionally simple:
  • no external dependency
  • thread-safe
  • good enough to expose metrics snapshots and structured debug logs
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Dict, Tuple


def _metric_key(name: str, tags: dict | None = None) -> str:
    if not tags:
        return name
    tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
    return f"{name}|{tag_str}"


class ObservabilityRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._counters: Dict[str, float] = defaultdict(float)
        self._gauges: Dict[str, float] = {}
        self._timings: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"count": 0.0, "sum": 0.0, "min": float("inf"), "max": 0.0}
        )

    def incr(self, name: str, value: float = 1.0, **tags) -> None:
        with self._lock:
            self._counters[_metric_key(name, tags)] += value

    def gauge(self, name: str, value: float, **tags) -> None:
        with self._lock:
            self._gauges[_metric_key(name, tags)] = value

    def observe(self, name: str, value: float, **tags) -> None:
        key = _metric_key(name, tags)
        with self._lock:
            stat = self._timings[key]
            stat["count"] += 1.0
            stat["sum"] += value
            stat["min"] = min(stat["min"], value)
            stat["max"] = max(stat["max"], value)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "timings": {
                    key: {
                        **value,
                        # Average is derived at snapshot time so write paths stay cheap.
                        "avg": (value["sum"] / value["count"]) if value["count"] else 0.0,
                    }
                    for key, value in self._timings.items()
                },
            }


OBSERVABILITY = ObservabilityRegistry()
