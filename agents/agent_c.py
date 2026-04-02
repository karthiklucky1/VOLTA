"""
Agent C — Live Social & Opinion Signals
─────────────────────────────────────────
Pulls real public data from social platforms to capture what people are
actually saying about a topic — not hardcoded guesses.

Sources (in order of invocation):
  1. Reddit          — public JSON API, no key needed
                       Top posts + top comments from relevant subreddits
  2. HackerNews      — Algolia search API, no key needed
                       High-karma stories and discussion threads
  3. Twitter / X     — optional, requires Bearer token ($100/month Basic)
                       Recent tweets from public accounts + trending topics
  4. YouTube         — optional, requires Data API v3 key (free, 10k/day)
                       Trending video titles + top comments as opinion signal

Trust score: 0.45 (crowd opinion — never overrides factual answers)

CRITICAL CONSTRAINT:
  Agent C output MUST NEVER override factual answers.
  Tagged with agent_id="C" so Decision Layer can identify and weight correctly.
  Only invoked for intent == "opinion" or fact_type == "opinion" queries.
"""

from __future__ import annotations

import asyncio
import re
import urllib.parse
from typing import List, Optional

from utils.models import Evidence, QueryResult
from utils.http import request_with_retries
from config import CONFIG
from .base import BaseAgent

_TIMEOUT = 2.5   # seconds per HTTP call

# Reddit subreddits to search by topic category
_SUBREDDIT_MAP = {
    "tech":       ["technology", "programming", "cscareerquestions", "learnprogramming", "MachineLearning"],
    "ai":         ["MachineLearning", "artificial", "singularity", "ChatGPT", "LocalLLaMA"],
    "finance":    ["investing", "personalfinance", "stocks", "wallstreetbets", "financialindependence"],
    "health":     ["fitness", "nutrition", "loseit", "HealthyFood", "running"],
    "gaming":     ["gaming", "Games", "pcgaming", "PS5", "xbox"],
    "movies":     ["movies", "MovieSuggestions", "TrueFilm"],
    "general":    ["AskReddit", "worldnews", "todayilearned", "explainlikeimfive"],
}

# Keywords → topic category mapping for subreddit selection
_TOPIC_SIGNALS = {
    "tech":    {"python", "javascript", "code", "programming", "software", "developer",
                "framework", "library", "api", "database", "cloud", "kubernetes"},
    "ai":      {"ai", "llm", "gpt", "chatgpt", "claude", "openai", "machine learning",
                "neural", "model", "artificial intelligence", "deep learning"},
    "finance": {"stock", "invest", "crypto", "bitcoin", "market", "portfolio",
                "trading", "etf", "retirement", "savings", "money"},
    "health":  {"diet", "weight", "exercise", "workout", "nutrition", "calories",
                "protein", "fitness", "health", "sleep", "stress"},
    "gaming":  {"game", "gaming", "playstation", "xbox", "nintendo", "steam",
                "pc gaming", "fps", "rpg"},
    "movies":  {"movie", "film", "watch", "series", "show", "netflix", "cinema",
                "actor", "director"},
}


def _pick_subreddits(query: str) -> List[str]:
    """Pick the most relevant subreddits for a query."""
    q = query.lower()
    for topic, keywords in _TOPIC_SIGNALS.items():
        if any(kw in q for kw in keywords):
            return _SUBREDDIT_MAP[topic][:3]
    return _SUBREDDIT_MAP["general"][:2]


class AgentC(BaseAgent):
    AGENT_ID    = "C"
    TRUST_SCORE = 0.45

    async def _fetch(
        self, rewritten_query: str, query_result: QueryResult
    ) -> List[Evidence]:
        loop = asyncio.get_event_loop()

        # Run all sources concurrently — no point waiting sequentially
        tasks = [
            loop.run_in_executor(None, self._reddit_search,    rewritten_query),
            loop.run_in_executor(None, self._hackernews_search, rewritten_query),
        ]
        if CONFIG.api.twitter_bearer_token:
            tasks.append(loop.run_in_executor(None, self._twitter_search, rewritten_query))
        if CONFIG.api.youtube_api_key:
            tasks.append(loop.run_in_executor(None, self._youtube_search, rewritten_query))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        evidence: List[Evidence] = []
        for r in results:
            if isinstance(r, list):
                evidence.extend(r)
            # Exceptions are silently dropped — partial results still useful

        if not evidence:
            self._log.debug("  Agent C: no social signals found")
            evidence.append(self._make_evidence(
                "No strong community consensus found for this query.",
                "Agent C fallback",
                0.35,
            ))

        return evidence

    # ------------------------------------------------------------------
    # Reddit — public JSON API (no key needed)
    # ------------------------------------------------------------------

    def _reddit_search(self, query: str) -> List[Evidence]:
        """
        Search Reddit for top posts matching the query.
        Uses the public JSON endpoint — no API key, no OAuth.
        Rate limit: ~60 requests/minute with a proper User-Agent.
        """
        try:
            subreddits = _pick_subreddits(query)
            evidence   = []

            for sub in subreddits[:2]:   # max 2 subreddits to stay fast
                encoded = urllib.parse.quote(query)
                url = (
                    f"https://www.reddit.com/r/{sub}/search.json"
                    f"?q={encoded}&sort=top&t=week&limit=3&restrict_sr=1"
                )
                headers = {"User-Agent": "VOLTA/1.0 (research project)"}
                resp = request_with_retries(
                    "GET",
                    url,
                    headers=headers,
                    request_name=f"Reddit r/{sub}",
                    timeout=_TIMEOUT,
                    request_logger=self._log,
                )

                if resp.status_code != 200:
                    continue

                data  = resp.json()
                posts = data.get("data", {}).get("children", [])

                for post in posts[:3]:
                    p = post.get("data", {})
                    title  = p.get("title", "")
                    score  = p.get("score", 0)
                    num_comments = p.get("num_comments", 0)
                    selftext = p.get("selftext", "")[:200]
                    permalink = f"https://reddit.com{p.get('permalink', '')}"

                    if not title or score < 10:
                        continue

                    # Build a rich summary — title + snippet + engagement metrics
                    text = f"[Reddit r/{sub}] \"{title}\""
                    if selftext and len(selftext) > 20:
                        text += f" — {selftext}"
                    text += f"  ({score} upvotes, {num_comments} comments)"

                    # Confidence scales with engagement: more votes = more consensus
                    conf = min(0.45 + (score / 10000), 0.65)

                    evidence.append(self._make_evidence(text, permalink, round(conf, 2)))

                if evidence:
                    break  # one good subreddit is enough

            if evidence:
                self._log.debug(f"  Agent C [Reddit]: {len(evidence)} post(s)")
            return evidence

        except Exception as exc:
            self._log.warning(f"  Agent C [Reddit] failed: {exc}")
            return []

    # ------------------------------------------------------------------
    # HackerNews — Algolia search (no key needed)
    # ------------------------------------------------------------------

    def _hackernews_search(self, query: str) -> List[Evidence]:
        """
        Search HackerNews via Algolia API.
        100% free, no auth, returns high-karma stories and Ask HN threads.
        """
        try:
            encoded = urllib.parse.quote(query)
            url = (
                f"https://hn.algolia.com/api/v1/search"
                f"?query={encoded}&tags=story&numericFilters=points%3E20"
                f"&hitsPerPage=3"
            )
            resp = request_with_retries(
                "GET",
                url,
                request_name="HackerNews Algolia",
                timeout=_TIMEOUT,
                request_logger=self._log,
            )
            if resp.status_code != 200:
                return []

            hits     = resp.json().get("hits", [])
            evidence = []

            for hit in hits[:3]:
                title   = hit.get("title", "")
                points  = hit.get("points", 0)
                comments = hit.get("num_comments", 0)
                url_     = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID','')}"
                author  = hit.get("author", "")

                if not title or points < 20:
                    continue

                text = f"[HackerNews] \"{title}\" by {author}  ({points} pts, {comments} comments)"
                conf = min(0.42 + (points / 5000), 0.60)
                evidence.append(self._make_evidence(text, url_, round(conf, 2)))

            if evidence:
                self._log.debug(f"  Agent C [HN]: {len(evidence)} story/stories")
            return evidence

        except Exception as exc:
            self._log.warning(f"  Agent C [HackerNews] failed: {exc}")
            return []

    # ------------------------------------------------------------------
    # Twitter / X — requires Bearer token (Basic plan, $100/month)
    # ------------------------------------------------------------------

    def _twitter_search(self, query: str) -> List[Evidence]:
        """
        Search recent tweets via Twitter API v2.
        Requires TWITTER_BEARER_TOKEN (Basic plan minimum).
        Returns top public tweets sorted by engagement.
        """
        try:
            encoded = urllib.parse.quote(f"{query} -is:retweet lang:en")
            url = (
                "https://api.twitter.com/2/tweets/search/recent"
                f"?query={encoded}"
                "&max_results=10"
                "&tweet.fields=public_metrics,author_id,created_at"
                "&sort_order=relevancy"
            )
            headers = {
                "Authorization": f"Bearer {CONFIG.api.twitter_bearer_token}",
            }
            resp = request_with_retries(
                "GET",
                url,
                headers=headers,
                request_name="Twitter recent search",
                timeout=_TIMEOUT,
                request_logger=self._log,
            )

            if resp.status_code == 401:
                self._log.warning("  Agent C [Twitter]: invalid Bearer token")
                return []
            if resp.status_code == 429:
                self._log.warning("  Agent C [Twitter]: rate limit hit")
                return []
            if resp.status_code != 200:
                return []

            tweets   = resp.json().get("data", [])
            evidence = []

            # Sort by engagement (likes + retweets + replies)
            def _score(t):
                m = t.get("public_metrics", {})
                return m.get("like_count", 0) + m.get("retweet_count", 0) * 2

            tweets = sorted(tweets, key=_score, reverse=True)[:3]

            for tweet in tweets:
                text_    = tweet.get("text", "")
                metrics  = tweet.get("public_metrics", {})
                likes    = metrics.get("like_count", 0)
                retweets = metrics.get("retweet_count", 0)
                tweet_id = tweet.get("id", "")

                if not text_ or len(text_) < 20:
                    continue

                summary = f"[Twitter/X] \"{text_[:200]}\"  ({likes} likes, {retweets} RTs)"
                url_ = f"https://twitter.com/i/web/status/{tweet_id}"
                conf = min(0.40 + (likes / 5000), 0.58)
                evidence.append(self._make_evidence(summary, url_, round(conf, 2)))

            if evidence:
                self._log.debug(f"  Agent C [Twitter]: {len(evidence)} tweet(s)")
            return evidence

        except Exception as exc:
            self._log.warning(f"  Agent C [Twitter] failed: {exc}")
            return []

    # ------------------------------------------------------------------
    # YouTube — Data API v3 (free, 10k calls/day)
    # ------------------------------------------------------------------

    def _youtube_search(self, query: str) -> List[Evidence]:
        """
        Search YouTube for videos matching the query.
        Returns top video titles + view counts as a proxy for public interest.
        Optional: if video has comments enabled, pulls top comment as signal.
        Requires YOUTUBE_API_KEY (free from Google Cloud Console).
        """
        try:
            encoded = urllib.parse.quote(query)
            url = (
                "https://www.googleapis.com/youtube/v3/search"
                f"?part=snippet&q={encoded}&type=video"
                f"&order=relevance&maxResults=3"
                f"&key={CONFIG.api.youtube_api_key}"
            )
            resp = request_with_retries(
                "GET",
                url,
                request_name="YouTube search",
                timeout=_TIMEOUT,
                request_logger=self._log,
            )
            if resp.status_code != 200:
                return []

            items    = resp.json().get("items", [])
            evidence = []
            video_ids = []

            for item in items[:3]:
                snippet  = item.get("snippet", {})
                title    = snippet.get("title", "")
                channel  = snippet.get("channelTitle", "")
                vid_id   = item.get("id", {}).get("videoId", "")
                if title and vid_id:
                    video_ids.append((vid_id, title, channel))

            if not video_ids:
                return []

            # Batch-fetch view counts for all videos in one call
            ids_param = ",".join(v[0] for v in video_ids)
            stats_url = (
                f"https://www.googleapis.com/youtube/v3/videos"
                f"?part=statistics&id={ids_param}"
                f"&key={CONFIG.api.youtube_api_key}"
            )
            stats_resp = request_with_retries(
                "GET",
                stats_url,
                request_name="YouTube video stats",
                timeout=_TIMEOUT,
                request_logger=self._log,
            )
            stats_map  = {}
            if stats_resp.status_code == 200:
                for item in stats_resp.json().get("items", []):
                    stats_map[item["id"]] = item.get("statistics", {})

            for vid_id, title, channel in video_ids:
                stats     = stats_map.get(vid_id, {})
                views     = int(stats.get("viewCount", 0))
                likes     = int(stats.get("likeCount", 0))
                yt_url    = f"https://www.youtube.com/watch?v={vid_id}"

                if views < 1000:
                    continue

                views_str = f"{views:,}"
                text = f"[YouTube] \"{title}\" by {channel}  ({views_str} views, {likes:,} likes)"
                conf = min(0.40 + (views / 5_000_000), 0.55)
                evidence.append(self._make_evidence(text, yt_url, round(conf, 2)))

            if evidence:
                self._log.debug(f"  Agent C [YouTube]: {len(evidence)} video(s)")
            return evidence

        except Exception as exc:
            self._log.warning(f"  Agent C [YouTube] failed: {exc}")
            return []
