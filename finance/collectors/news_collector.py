"""
News Collector
──────────────
Ingests finance-relevant news from three sources:

  1. Finnhub  — company/market news, real-time. Tier 2. (key required)
  2. NewsAPI  — broad finance news. Tier 2. (reuses VOLTA core key)
  3. GDELT    — global event coverage. Tier 2. (no key — completely free)

All articles are normalized to RawEvent objects and pushed to the queue.
Deduplication is done by URL hash to avoid the same story being processed twice.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import logging
from typing import Optional

import requests

from ..models import RawEvent, SourceTier
from ..config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.news")

_FINNHUB_BASE  = "https://finnhub.io/api/v1"
_GDELT_BASE    = "https://api.gdeltproject.org/api/v2/doc/doc"
_NEWSAPI_BASE  = "https://newsapi.org/v2"

# Finance-specific keywords for GDELT/NewsAPI filtering
_FINANCE_KEYWORDS = (
    "stock market OR crypto OR bitcoin OR ethereum OR NYSE OR NASDAQ OR "
    "earnings OR IPO OR Federal Reserve OR inflation OR SEC OR treasury"
)

# Poll intervals
_FINNHUB_INTERVAL = 120    # 2 min — generous for free tier
_GDELT_INTERVAL   = 900    # 15 min — GDELT updates every 15 min
_NEWSAPI_INTERVAL = 300    # 5 min


class NewsCollector:
    """
    Collects finance news from Finnhub, GDELT, and NewsAPI.
    Pushes RawEvent objects to the shared queue.
    """

    def __init__(self, queue: asyncio.Queue):
        self._queue  = queue
        self._seen:  set[str] = set()   # dedup by URL hash

    # ── Public API ────────────────────────────────────────────────────────

    async def start(self) -> None:
        logger.info("NewsCollector starting…")
        tasks = [self._gdelt_loop()]   # GDELT always runs (no key)
        if FINANCE_CONFIG.has_finnhub():
            tasks.append(self._finnhub_loop())
        if FINANCE_CONFIG.newsapi_key:
            tasks.append(self._newsapi_loop())
        await asyncio.gather(*tasks)

    # ── Finnhub ───────────────────────────────────────────────────────────

    async def _finnhub_loop(self) -> None:
        while True:
            try:
                loop = asyncio.get_event_loop()
                events = await loop.run_in_executor(None, self._fetch_finnhub)
                for ev in events:
                    await self._queue.put(ev)
                await asyncio.sleep(_FINNHUB_INTERVAL)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Finnhub loop error: {exc}")
                await asyncio.sleep(60)

    def _fetch_finnhub(self) -> list[RawEvent]:
        events: list[RawEvent] = []
        try:
            # General market news (category=general)
            resp = requests.get(
                f"{_FINNHUB_BASE}/news",
                params={"category": "general", "token": FINANCE_CONFIG.finnhub_key},
                timeout=8,
            )
            articles = resp.json() if resp.status_code == 200 else []
            for a in articles[:20]:    # top 20 per poll
                ev = self._finnhub_to_event(a)
                if ev:
                    events.append(ev)
        except Exception as exc:
            logger.warning(f"Finnhub fetch error: {exc}")
        return events

    def _finnhub_to_event(self, article: dict) -> Optional[RawEvent]:
        url = article.get("url", "")
        if not url:
            return None
        uid = self._uid(url)
        if uid in self._seen:
            return None
        self._seen.add(uid)
        ts_raw = article.get("datetime", 0)
        ts = (
            datetime.datetime.utcfromtimestamp(ts_raw)
            if ts_raw else datetime.datetime.utcnow()
        )
        return RawEvent(
            event_id    = uid,
            source      = "finnhub",
            source_tier = SourceTier.TIER_2,
            timestamp   = ts,
            title       = article.get("headline", ""),
            text        = article.get("summary", "") or article.get("headline", ""),
            url         = url,
            raw         = article,
        )

    # ── GDELT ─────────────────────────────────────────────────────────────

    async def _gdelt_loop(self) -> None:
        while True:
            try:
                loop = asyncio.get_event_loop()
                events = await loop.run_in_executor(None, self._fetch_gdelt)
                for ev in events:
                    await self._queue.put(ev)
                logger.debug(f"GDELT: {len(events)} new event(s)")
                await asyncio.sleep(_GDELT_INTERVAL)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"GDELT loop error: {exc}")
                await asyncio.sleep(120)

    def _fetch_gdelt(self) -> list[RawEvent]:
        """
        Query GDELT DOC 2.0 API for finance/market articles from last 15 minutes.
        Returns ArtList (article URLs + metadata) format.
        """
        events: list[RawEvent] = []
        try:
            params = {
                "query":      _FINANCE_KEYWORDS,
                "mode":       "ArtList",
                "maxrecords": 25,
                "format":     "json",
                "timespan":   "15min",
                "sort":       "DateDesc",
            }
            resp = requests.get(_GDELT_BASE, params=params, timeout=15)
            if resp.status_code != 200:
                return events
            data = resp.json()
            articles = data.get("articles", [])
            for a in articles:
                ev = self._gdelt_to_event(a)
                if ev:
                    events.append(ev)
        except Exception as exc:
            logger.warning(f"GDELT fetch error: {exc}")
        return events

    def _gdelt_to_event(self, article: dict) -> Optional[RawEvent]:
        url = article.get("url", "")
        if not url:
            return None
        uid = self._uid(url)
        if uid in self._seen:
            return None
        self._seen.add(uid)
        # GDELT seendate format: YYYYMMDDHHMMSS
        seendate = article.get("seendate", "")
        try:
            ts = datetime.datetime.strptime(seendate, "%Y%m%dT%H%M%SZ")
        except Exception:
            ts = datetime.datetime.utcnow()
        return RawEvent(
            event_id    = uid,
            source      = "gdelt",
            source_tier = SourceTier.TIER_2,
            timestamp   = ts,
            title       = article.get("title", ""),
            text        = article.get("title", ""),   # GDELT doesn't give full text
            url         = url,
            raw         = article,
        )

    # ── NewsAPI ───────────────────────────────────────────────────────────

    async def _newsapi_loop(self) -> None:
        while True:
            try:
                loop = asyncio.get_event_loop()
                events = await loop.run_in_executor(None, self._fetch_newsapi)
                for ev in events:
                    await self._queue.put(ev)
                await asyncio.sleep(_NEWSAPI_INTERVAL)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"NewsAPI loop error: {exc}")
                await asyncio.sleep(120)

    def _fetch_newsapi(self) -> list[RawEvent]:
        events: list[RawEvent] = []
        try:
            resp = requests.get(
                f"{_NEWSAPI_BASE}/everything",
                params={
                    "q":        "stocks OR crypto OR bitcoin OR nasdaq OR earnings",
                    "language": "en",
                    "sortBy":   "publishedAt",
                    "pageSize": 20,
                    "apiKey":   FINANCE_CONFIG.newsapi_key,
                },
                timeout=8,
            )
            articles = resp.json().get("articles", []) if resp.status_code == 200 else []
            for a in articles:
                ev = self._newsapi_to_event(a)
                if ev:
                    events.append(ev)
        except Exception as exc:
            logger.warning(f"NewsAPI fetch error: {exc}")
        return events

    def _newsapi_to_event(self, article: dict) -> Optional[RawEvent]:
        url = article.get("url", "")
        if not url:
            return None
        uid = self._uid(url)
        if uid in self._seen:
            return None
        self._seen.add(uid)
        try:
            ts = datetime.datetime.fromisoformat(
                article.get("publishedAt", "").replace("Z", "+00:00")
            ).replace(tzinfo=None)
        except Exception:
            ts = datetime.datetime.utcnow()
        text = " ".join(filter(None, [article.get("title", ""), article.get("description", "")]))
        return RawEvent(
            event_id    = uid,
            source      = "newsapi",
            source_tier = SourceTier.TIER_2,
            timestamp   = ts,
            title       = article.get("title", ""),
            text        = text,
            url         = url,
            raw         = article,
        )

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _uid(url: str) -> str:
        return hashlib.md5(url.encode()).hexdigest()[:16]
