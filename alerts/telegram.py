"""
VOLTA Alert System — Telegram Notifications
─────────────────────────────────────────────
Sends you a Telegram message when something critical breaks in VOLTA.
No dashboards, no log-watching — just a ping on your phone.

Setup (2 minutes):
  1. Message @BotFather on Telegram → /newbot → copy the token
  2. Message @userinfobot → copy your Chat ID
  3. Add to .env:
       TELEGRAM_BOT_TOKEN=123456:ABC-your-token
       TELEGRAM_CHAT_ID=123456789

What triggers an alert:
  - LLM failures  (Groq down, API key invalid)
  - Agent failures (3 failures in 5 minutes)
  - Pipeline crashes (unexpected exception in run())
  - Database write errors

Design goals:
  - Never raises — always silently logs if Telegram unreachable
  - Never blocks the pipeline — Telegram errors do NOT affect query answers
  - Smart throttling — max 1 alert per component per 5 minutes (no spam)
  - Works without Telegram — just logs at DEBUG level if not configured
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from typing import Optional

import requests

from utils.logging import get_logger
from utils.security import redact_sensitive_text

logger = get_logger("alerts.telegram")

# ---------------------------------------------------------------------------
# Config — refreshed from environment before each send attempt
# ---------------------------------------------------------------------------

_BOT_TOKEN: str = ""
_CHAT_ID:   str = ""
_ENABLED:   bool = False
_CONFIG_SNAPSHOT: tuple[str, str] = ("", "")


def _load_config(log_changes: bool = True) -> None:
    global _BOT_TOKEN, _CHAT_ID, _ENABLED, _CONFIG_SNAPSHOT
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    snapshot = (token, chat_id)
    changed = snapshot != _CONFIG_SNAPSHOT
    _BOT_TOKEN = token
    _CHAT_ID   = chat_id
    _ENABLED   = bool(_BOT_TOKEN and _CHAT_ID)
    _CONFIG_SNAPSHOT = snapshot
    if _ENABLED and (changed or log_changes):
        logger.info("Telegram alerts enabled")
    elif (not _ENABLED) and (changed or log_changes):
        logger.debug(
            "Telegram alerts disabled — set TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID to enable"
        )


_load_config()

# ---------------------------------------------------------------------------
# Core send function
# ---------------------------------------------------------------------------

_ICONS = {
    "INFO":     "ℹ️",
    "WARNING":  "⚠️",
    "ERROR":    "🔴",
    "CRITICAL": "🚨",
}


def send_alert(
    level:     str,
    component: str,
    message:   str,
    context:   str = "",
) -> bool:
    """
    Fire a Telegram alert. Best-effort — never raises.

    Args:
        level:     "INFO" | "WARNING" | "ERROR" | "CRITICAL"
        component: short name, e.g. "groq", "agent_b", "pipeline"
        message:   human-readable description of what happened
        context:   optional extra detail (e.g. exception traceback, truncated)

    Returns:
        True if message was delivered successfully.

    Example:
        send_alert("ERROR", "groq", "GROQ_API_KEY rejected — switching to Cerebras")
        send_alert("CRITICAL", "pipeline", "run() crashed", context=str(exc))
    """
    # Re-read env just-in-time so alerts still work when .env is loaded after import.
    _load_config(log_changes=False)
    safe_message = redact_sensitive_text(message)  # Never ship raw secrets into outbound alerts.
    safe_context = redact_sensitive_text(context)
    if not _ENABLED:
        logger.debug(f"[alert suppressed — Telegram not configured]  {level}  {component}: {safe_message}")
        return False

    icon = _ICONS.get(level, "⚪")
    ts   = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    # Use plain text instead of Markdown so exception strings cannot break delivery.
    text = (
        f"{icon} VOLTA {level}\n"
        f"[{component}]\n"
        f"{safe_message}"
    )
    if safe_context:
        # Keep the payload short and formatting-safe during production incidents.
        text += f"\nContext:\n{safe_context[:300]}"
    text += f"\n{ts}"

    try:
        url  = f"https://api.telegram.org/bot{_BOT_TOKEN}/sendMessage"
        resp = requests.post(
            url,
            json={
                "chat_id": _CHAT_ID,
                "text":    text,
            },
            timeout=5,
        )
        if resp.ok:
            logger.info(f"Telegram alert sent: [{level}] {component} — {safe_message}")
            return True
        else:
            logger.warning(f"Telegram API error {resp.status_code}: {resp.text[:120]}")
            return False
    except Exception as exc:
        logger.warning(f"Failed to send Telegram alert (network?): {exc}")
        return False


# ---------------------------------------------------------------------------
# AlertManager — smart throttling + threshold-based firing
# ---------------------------------------------------------------------------

class AlertManager:
    """
    Tracks consecutive failures per component and fires an alert only
    after a configurable threshold is reached within a time window.

    This prevents alert spam — a single transient 503 won't wake you up,
    but 3 failures in 5 minutes will.

    Usage:
        mgr = AlertManager()

        # Call on each failure:
        mgr.record_failure("groq", "ConnectionError: timeout")

        # Call when component recovers:
        mgr.record_success("groq")
    """

    def __init__(
        self,
        threshold:      int = 3,    # failures before alert fires
        window_seconds: int = 300,  # sliding window to count failures in
    ) -> None:
        self._threshold = threshold
        self._window    = window_seconds
        self._failures: dict[str, list[float]] = defaultdict(list)  # component → [timestamps]
        self._last_alert: dict[str, float] = {}                     # component → last alert ts
        self._lock = threading.Lock()

    def record_failure(self, component: str, error: str = "") -> None:
        """
        Record one failure for this component.
        Fires a Telegram alert when threshold is crossed — at most once per window.
        """
        now = time.time()
        with self._lock:
            # Expire old entries outside the sliding window
            self._failures[component] = [
                t for t in self._failures[component]
                if now - t < self._window
            ]
            self._failures[component].append(now)
            count = len(self._failures[component])

            logger.debug(f"AlertManager: {component} failure #{count} in last {self._window}s")

            if count >= self._threshold:
                last_sent = self._last_alert.get(component, 0.0)
                if now - last_sent > self._window:          # don't re-alert within the window
                    self._last_alert[component] = now
                    level = "CRITICAL" if count >= self._threshold * 2 else "ERROR"
                    send_alert(
                        level     = level,
                        component = component,
                        message   = f"{count} failures in {self._window // 60} min — automatic fallback active",
                        context   = error[:300],
                    )

    def record_success(self, component: str) -> None:
        """
        Reset the failure counter for this component after it recovers.
        Optionally fires an INFO alert if it was previously in error state.
        """
        with self._lock:
            prev_count = len(self._failures.get(component, []))
            self._failures[component] = []

        if prev_count >= self._threshold:
            # Component was in error — celebrate the recovery
            send_alert(
                level     = "INFO",
                component = component,
                message   = f"✅ Recovered after {prev_count} failures — back to normal",
            )
            logger.info(f"AlertManager: {component} recovered ({prev_count} prior failures cleared)")

    def failure_count(self, component: str) -> int:
        """How many failures recorded for this component in the current window."""
        now = time.time()
        with self._lock:
            return sum(
                1 for t in self._failures.get(component, [])
                if now - t < self._window
            )


# ---------------------------------------------------------------------------
# Module-level singleton — import this everywhere
# ---------------------------------------------------------------------------

ALERT_MANAGER = AlertManager(threshold=3, window_seconds=300)
