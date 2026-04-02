"""
Social Collector
────────────────
Ingests social signal data from Reddit (Tier 3 — low trust, high noise).

Subreddits monitored:
  r/wallstreetbets  — US stocks, options, meme stocks
  r/CryptoCurrency  — crypto sentiment and news
  r/investing       — longer-term fundamental discussion
  r/stocks          — mixed stock discussion
  r/Bitcoin         — BTC-specific
  r/ethereum        — ETH-specific

Social signals are NEVER used as primary evidence.
They are sentiment + novelty boosters applied on top of Tier 1/2 signals.

Requires:
  REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT
  (all available free on reddit.com/prefs/apps)
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import logging
import re
from typing import Optional

import requests

from ..models import RawEvent, SourceTier
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.social")

_REDDIT_BASE     = "https://oauth.reddit.com"
_TOKEN_URL       = "https://www.reddit.com/api/v1/access_token"
_POLL_INTERVAL   = 180   # 3 minutes — polite to Reddit's API

# Subreddits to monitor
_SUBREDDITS = [
    "wallstreetbets",
    "CryptoCurrency",
    "investing",
    "stocks",
    "Bitcoin",
    "ethereum",
    "options",
]

# Cashtag pattern — $TSLA, $BTC, $ETH, etc.
_CASHTAG_RE = re.compile(r"\$([A-Z]{1,6})\b")


class SocialCollector:
    """
    Monitors Reddit for finance-relevant posts.
    Extracts cashtags and pushes RawEvent objects to the queue.
    """

    def __init__(self, queue: asyncio.Queue):
        self._queue       = queue
        self._token:   Optional[str] = None
        self._token_exp: float       = 0.0
        self._seen:    set[str]      = set()

    # ── Public API ────────────────────────────────────────────────────────

    async def start(self) -> None:
        if not FINANCE_CONFIG.has_reddit():
            logger.info("Reddit credentials not set — social collector inactive. "
                        "Add REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET to .env")
            return
        logger.info(f"SocialCollector starting — {len(_SUBREDDITS)} subreddits")
        await self._poll_loop()

    # ── Poll loop ─────────────────────────────────────────────────────────

    async def _poll_loop(self) -> None:
        while True:
            try:
                loop = asyncio.get_event_loop()
                events = await loop.run_in_executor(None, self._fetch_all_subreddits)
                for ev in events:
                    await self._queue.put(ev)
                logger.debug(f"Reddit: {len(events)} new post(s)")
                await asyncio.sleep(_POLL_INTERVAL)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Reddit poll error: {exc}")
                await asyncio.sleep(60)

    def _fetch_all_subreddits(self) -> list[RawEvent]:
        token = self._get_token()
        if not token:
            return []
        events: list[RawEvent] = []
        headers = {
            "Authorization": f"Bearer {token}",
            "User-Agent":    FINANCE_CONFIG.reddit_user_agent,
        }
        for sub in _SUBREDDITS:
            try:
                resp = requests.get(
                    f"{_REDDIT_BASE}/r/{sub}/new",
                    headers=headers,
                    params={"limit": 10},
                    timeout=8,
                )
                if resp.status_code != 200:
                    continue
                posts = resp.json().get("data", {}).get("children", [])
                for post in posts:
                    ev = self._post_to_event(post.get("data", {}), sub)
                    if ev:
                        events.append(ev)
            except Exception as exc:
                logger.warning(f"Reddit r/{sub} error: {exc}")
        return events

    def _post_to_event(self, post: dict, subreddit: str) -> Optional[RawEvent]:
        post_id = post.get("id", "")
        if not post_id or post_id in self._seen:
            return None
        self._seen.add(post_id)

        title    = post.get("title", "")
        selftext = post.get("selftext", "")
        url      = f"https://reddit.com{post.get('permalink', '')}"
        text     = f"{title}. {selftext}".strip(". ")

        # Only keep posts with cashtags or finance keywords
        cashtags = _CASHTAG_RE.findall(title + " " + selftext)
        if not cashtags and not self._has_finance_keyword(text):
            return None

        ts = datetime.datetime.utcfromtimestamp(post.get("created_utc", 0))

        return RawEvent(
            event_id    = f"reddit_{post_id}",
            source      = f"reddit/{subreddit}",
            source_tier = SourceTier.TIER_3,
            timestamp   = ts,
            title       = title,
            text        = text[:500],    # cap at 500 chars
            url         = url,
            raw         = {
                "score":    post.get("score", 0),
                "comments": post.get("num_comments", 0),
                "cashtags": cashtags,
                "upvote_ratio": post.get("upvote_ratio", 0.5),
                "subreddit": subreddit,
            },
        )

    # ── Auth ──────────────────────────────────────────────────────────────

    def _get_token(self) -> Optional[str]:
        import time
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        try:
            resp = requests.post(
                _TOKEN_URL,
                data={"grant_type": "client_credentials"},
                auth=(FINANCE_CONFIG.reddit_client_id, FINANCE_CONFIG.reddit_secret),
                headers={"User-Agent": FINANCE_CONFIG.reddit_user_agent},
                timeout=8,
            )
            data = resp.json()
            self._token     = data.get("access_token")
            self._token_exp = time.time() + data.get("expires_in", 3600)
            return self._token
        except Exception as exc:
            logger.warning(f"Reddit token error: {exc}")
            return None

    # ── Helpers ───────────────────────────────────────────────────────────

    _FINANCE_KEYWORDS = frozenset({
        "stock", "stocks", "crypto", "bitcoin", "ethereum", "market",
        "bullish", "bearish", "calls", "puts", "options", "yolo",
        "squeeze", "short", "long", "earnings", "ipo", "sec",
        "nasdaq", "spy", "qqq", "hedge", "rally", "crash", "dump", "moon",
    })

    def _has_finance_keyword(self, text: str) -> bool:
        words = set(text.lower().split())
        return bool(words & self._FINANCE_KEYWORDS)
