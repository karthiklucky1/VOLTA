"""
Event Extractor
───────────────
From a raw text article, extracts:
  - event_type   : what kind of event is this?
  - sentiment    : -1.0 (very bearish) to +1.0 (very bullish)
  - magnitude    : 0.0 (minor) to 1.0 (massive)
  - novelty      : 0.0 (old news) to 1.0 (breaking)

All rules-based + weighted keyword approach.
No LLM call here — this needs to be fast (< 2ms per article).
The LLM layer is reserved for explanation generation.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass
from typing import Optional

from ..models import EventType, SourceTier


@dataclass
class ExtractedEvent:
    event_type: EventType
    sentiment:  float           # -1.0 to +1.0
    magnitude:  float           # 0.0 to 1.0
    novelty:    float           # 0.0 to 1.0
    direction:  str             # "bullish" | "bearish" | "neutral"
    key_phrase: str             # the phrase that triggered this classification


# ── Keyword signal tables ─────────────────────────────────────────────────────

# (pattern, event_type, base_sentiment, base_magnitude)
_EVENT_RULES: list[tuple[re.Pattern, EventType, float, float]] = [
    # Earnings
    (re.compile(r"\b(beat|beats|topped|exceeded|surpassed).{0,30}(earnings|estimates|expectations|consensus)\b", re.I),
     EventType.EARNINGS_BEAT, +0.75, 0.80),
    (re.compile(r"\b(miss|missed|fell short|below).{0,30}(earnings|estimates|expectations|consensus)\b", re.I),
     EventType.EARNINGS_MISS, -0.75, 0.80),

    # Guidance
    (re.compile(r"\b(raised|raise|raised guidance|lifts outlook|increased guidance)\b", re.I),
     EventType.GUIDANCE_RAISE, +0.65, 0.70),
    (re.compile(r"\b(cut|cuts|lowered|reduced|withdrawn).{0,20}(guidance|outlook|forecast)\b", re.I),
     EventType.GUIDANCE_CUT, -0.70, 0.75),

    # Regulatory
    (re.compile(r"\b(approved|approved by|fda approval|sec approved|greenlights)\b", re.I),
     EventType.REGULATORY_APPROVE, +0.80, 0.85),
    (re.compile(r"\b(rejected|denied|blocked|banned|sec rejects|fda rejects)\b", re.I),
     EventType.REGULATORY_REJECT, -0.80, 0.85),

    # ETF
    (re.compile(r"\betf.{0,30}(filing|filed|application|applied)\b", re.I),
     EventType.ETF_FILING, +0.40, 0.55),
    (re.compile(r"\betf.{0,30}(approved|approval|greenlighted)\b", re.I),
     EventType.ETF_APPROVAL, +0.85, 0.90),

    # Hack / exploit
    (re.compile(r"\b(hacked|hack|exploit|exploited|breach|stolen|theft|rug pull|exit scam)\b", re.I),
     EventType.HACK_EXPLOIT, -0.90, 0.95),

    # Management change
    (re.compile(r"\b(ceo|cfo|cto|founder).{0,20}(resign|fired|steps down|replaced|leaves|ousted)\b", re.I),
     EventType.MANAGEMENT_CHANGE, -0.55, 0.65),
    (re.compile(r"\b(appoints|names|hires).{0,30}(ceo|cfo|cto|president)\b", re.I),
     EventType.MANAGEMENT_CHANGE, +0.20, 0.40),

    # Buyback / dilution
    (re.compile(r"\b(buyback|share repurchase|repurchasing)\b", re.I),
     EventType.BUYBACK, +0.50, 0.55),
    (re.compile(r"\b(dilution|dilutive|secondary offering|new shares|stock offering)\b", re.I),
     EventType.DILUTION, -0.55, 0.60),

    # Layoffs / partnership
    (re.compile(r"\b(layoffs|laid off|job cuts|workforce reduction|firing)\b", re.I),
     EventType.LAYOFFS, -0.40, 0.50),
    (re.compile(r"\b(partnership|partners with|deal with|agreement with|collaboration)\b", re.I),
     EventType.PARTNERSHIP, +0.35, 0.45),

    # Price cut
    (re.compile(r"\b(price cut|price reduction|reduces price|lowers price)\b", re.I),
     EventType.PRICE_CUT, -0.30, 0.45),  # ambiguous — can be volume play or margin concern

    # Macro
    (re.compile(r"\b(rate hike|raises rates|hawkish|tightening|fed hikes)\b", re.I),
     EventType.MACRO_SHOCK, -0.50, 0.70),
    (re.compile(r"\b(rate cut|lowers rates|dovish|easing|fed cuts)\b", re.I),
     EventType.MACRO_SHOCK, +0.50, 0.65),
    (re.compile(r"\b(recession|crash|crisis|collapse|meltdown|bank run)\b", re.I),
     EventType.MACRO_SHOCK, -0.80, 0.90),

    # Whale movements
    (re.compile(r"\b(whale|large wallet|moved.{0,20}million.{0,20}(btc|eth|bitcoin|ethereum))\b", re.I),
     EventType.WHALE_MOVEMENT, -0.20, 0.60),   # whales moving to exchange = bearish
]

# Pure sentiment boosters (no event type change, just tilt sentiment)
_BULLISH_SIGNALS = re.compile(
    r"\b(surge|surged|rally|rallied|soars|soared|jumps|jumped|gains|skyrockets|"
    r"all.time high|record high|breakout|bullish|moon|accumulation|buy the dip|"
    r"strong demand|record revenue|beats expectations|upgrade|outperform)\b", re.I
)
_BEARISH_SIGNALS = re.compile(
    r"\b(plunge|plunged|drop|dropped|crash|crashed|tumble|tumbled|sink|sunk|"
    r"all.time low|breakdown|bearish|sell.off|massive selloff|downgrade|"
    r"underperform|weak|disappointing|concern|warning|risk|lawsuit|investigation|"
    r"fraud|bankrupt|default|delisted)\b", re.I
)

# Recency signals for novelty scoring
_BREAKING_SIGNALS = re.compile(
    r"\b(breaking|just announced|just released|breaking news|alert|flash|"
    r"developing|urgent|right now|moments ago|hours ago)\b", re.I
)


class EventExtractor:
    """
    Extracts structured event information from text without an LLM call.
    Fast, deterministic, and runs synchronously.
    """

    def extract(
        self,
        title: str,
        text: str,
        source_tier: SourceTier,
        timestamp: Optional[datetime.datetime] = None,
    ) -> ExtractedEvent:
        full_text = f"{title} {text}"
        ts = timestamp or datetime.datetime.utcnow()

        # 1. Match event rules (first match wins — ordered by specificity above)
        event_type    = EventType.GENERAL_NEWS
        base_sentiment = 0.0
        base_magnitude = 0.30
        key_phrase     = ""

        for pattern, etype, sent, mag in _EVENT_RULES:
            m = pattern.search(full_text)
            if m:
                event_type     = etype
                base_sentiment = sent
                base_magnitude = mag
                key_phrase     = m.group(0)
                break

        # 2. Sentiment adjustment from boosters
        bull_count = len(_BULLISH_SIGNALS.findall(full_text))
        bear_count = len(_BEARISH_SIGNALS.findall(full_text))
        sentiment_adj = (bull_count - bear_count) * 0.08
        sentiment = max(-1.0, min(1.0, base_sentiment + sentiment_adj))

        # 3. Magnitude boost from source tier
        tier_boost = {SourceTier.TIER_1: 0.10, SourceTier.TIER_2: 0.0, SourceTier.TIER_3: -0.10}
        magnitude = max(0.0, min(1.0, base_magnitude + tier_boost.get(source_tier, 0.0)))

        # Tier 3 (Reddit) gets additional magnitude penalty — noisy source
        if source_tier == SourceTier.TIER_3:
            magnitude *= 0.6
            # But high upvote/comment posts get some magnitude back
            # (raw dict not available here — handled in mapper)

        # 4. Novelty — based on recency + breaking signals
        age_hours = (datetime.datetime.utcnow() - ts).total_seconds() / 3600
        recency_novelty = max(0.0, 1.0 - age_hours / 24)   # decays to 0 over 24h
        breaking_boost  = 0.20 if _BREAKING_SIGNALS.search(full_text) else 0.0
        novelty = min(1.0, recency_novelty + breaking_boost)

        # 5. Direction label
        if sentiment >= 0.15:
            direction = "bullish"
        elif sentiment <= -0.15:
            direction = "bearish"
        else:
            direction = "neutral"

        return ExtractedEvent(
            event_type = event_type,
            sentiment  = round(sentiment, 3),
            magnitude  = round(magnitude, 3),
            novelty    = round(novelty, 3),
            direction  = direction,
            key_phrase = key_phrase or "general finance news",
        )


# Module-level singleton
EVENT_EXTRACTOR = EventExtractor()
