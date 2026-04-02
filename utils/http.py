"""
VOLTA HTTP Retry Helper
───────────────────────
Shared outbound HTTP helper with bounded retries and exponential backoff.
"""

from __future__ import annotations

import time
from email.utils import parsedate_to_datetime
from typing import Any, Optional

import requests

from config import CONFIG
from utils.logging import get_logger
from utils.metrics import OBSERVABILITY

logger = get_logger("utils.http")


def request_with_retries(
    method: str,
    url: str,
    *,
    request_name: str,
    timeout: float,
    request_logger=None,
    **kwargs: Any,
) -> requests.Response:
    active_logger = request_logger or logger
    max_attempts = max(1, CONFIG.reliability.http_retry_attempts)
    delay = max(0.0, CONFIG.reliability.http_initial_backoff_seconds)
    max_delay = max(delay, CONFIG.reliability.http_max_backoff_seconds)
    retryable_statuses = set(CONFIG.reliability.http_retry_statuses)

    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.request(method, url, timeout=timeout, **kwargs)
        except (requests.Timeout, requests.ConnectionError) as exc:
            OBSERVABILITY.incr(
                "http.request.error",
                target=request_name,
                kind=exc.__class__.__name__,
            )
            if attempt >= max_attempts:
                raise
            sleep_for = min(delay, max_delay)
            OBSERVABILITY.incr(
                "http.request.retry",
                target=request_name,
                reason=exc.__class__.__name__,
            )
            active_logger.warning(
                f"  {request_name}: {exc.__class__.__name__} on attempt "
                f"{attempt}/{max_attempts}; retrying in {sleep_for:.2f}s"
            )
            time.sleep(sleep_for)  # Back off before retrying so flaky upstreams are not hammered.
            delay = _next_delay(delay, max_delay)
            continue

        if response.status_code not in retryable_statuses:
            return response

        OBSERVABILITY.incr(
            "http.request.retryable_status",
            target=request_name,
            status=str(response.status_code),
        )
        if attempt >= max_attempts:
            return response

        retry_after = _retry_after_seconds(response)
        sleep_for = min(retry_after, max_delay) if retry_after is not None else min(delay, max_delay)
        OBSERVABILITY.incr(
            "http.request.retry",
            target=request_name,
            reason=f"status_{response.status_code}",
        )
        active_logger.warning(
            f"  {request_name}: HTTP {response.status_code} on attempt "
            f"{attempt}/{max_attempts}; retrying in {sleep_for:.2f}s"
        )
        time.sleep(sleep_for)  # Respect Retry-After when available; otherwise use bounded exponential backoff.
        delay = _next_delay(delay, max_delay)

    raise RuntimeError(f"{request_name}: retry loop exhausted unexpectedly")


def _next_delay(current: float, max_delay: float) -> float:
    next_delay = current * 2 if current > 0 else CONFIG.reliability.http_initial_backoff_seconds
    return min(next_delay, max_delay)


def _retry_after_seconds(response: requests.Response) -> Optional[float]:
    header = response.headers.get("Retry-After", "").strip()
    if not header:
        return None
    try:
        return max(0.0, float(header))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(header)
        except (TypeError, ValueError):
            return None
        return max(0.0, retry_at.timestamp() - time.time())
