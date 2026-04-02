"""
VOLTA Context Injector
───────────────────────
Sits between the Query Router and LLM generation.
Pulls relevant personal context from the user's PersonalStore and
injects it into the LLM prompt so answers are personalised.

What gets injected:
  - User preferences (diet type, coding language, skill level, health goals)
  - Last 3 relevant conversations on the same topic
  - Inferred facts VOLTA learned about them over time

What does NOT get injected:
  - Universal VOLTA cache facts (those come from agents)
  - Other users' data (strict user_id isolation)
  - Sensitive data like email or coins balance

The injector also auto-detects preferences from the current query
and saves them back to the personal store for future use.
"""

from __future__ import annotations

import re
from typing import Optional

from utils.models import QueryResult
from user.personal_store import PersonalStore, UserPreference
from utils.logging import get_logger

logger = get_logger("user.context_injector")


# Preference signals — patterns in query that reveal user preferences
_PREFERENCE_PATTERNS = [
    # Diet
    (r"\b(vegetarian|vegan|keto|paleo|halal|kosher|gluten.free)\b", "diet_type"),
    (r"\b(diabetic|diabetes)\b",                                     "health_condition"),
    (r"\b(lose weight|weight loss|fat loss)\b",                      "health_goal"),
    (r"\b(gain muscle|muscle gain|bulk)\b",                          "health_goal"),

    # Coding
    (r"\bin (python|javascript|java|typescript|go|rust|c\+\+|kotlin|swift)\b", "coding_language"),
    (r"\b(beginner|just started|new to|learning)\b",                 "skill_level"),
    (r"\b(advanced|senior|expert|professional)\b",                   "skill_level"),

    # Location / market
    (r"\b(india|indian|bse|nse|sensex|nifty)\b",                    "market_region"),
    (r"\b(us|american|nyse|nasdaq|s&p)\b",                           "market_region"),
]


class ContextInjector:
    """
    Reads personal context and injects it into LLM prompts.
    Also detects and saves preferences from incoming queries.
    """

    def __init__(self, personal_store: PersonalStore) -> None:
        self._store = personal_store

    # ------------------------------------------------------------------
    # Main method — call before LLM generation
    # ------------------------------------------------------------------

    def build_context(
        self,
        user_id: Optional[str],
        query_result: QueryResult,
    ) -> str:
        """
        Returns a context string to prepend to the LLM system prompt.
        Returns empty string if no user_id or no relevant context found.
        """
        if not user_id:
            return ""

        # Auto-detect and save preferences from this query
        self._detect_and_save_preferences(user_id, query_result.raw_query)

        # Build context summary from personal store
        context = self._store.get_context_summary(
            user_id, query_result.fact_type
        )

        if context:
            logger.debug(f"  Context injected for {user_id[:8]}... ({len(context)} chars)")
        else:
            logger.debug(f"  No personal context for {user_id[:8]}...")

        return context

    # ------------------------------------------------------------------
    # Preference detection — auto-learns from queries
    # ------------------------------------------------------------------

    def _detect_and_save_preferences(self, user_id: str, raw_query: str) -> None:
        """
        Scan the incoming query for signals that reveal user preferences.
        Saves detected preferences to the personal store as 'inferred'.
        """
        q_lower = raw_query.lower()

        for pattern, pref_key in _PREFERENCE_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                value = match.group(1) if match.lastindex else match.group(0)
                value = value.strip().lower()

                # Explicit preferences always win over inferred query signals.
                if self._store.get_preference_source(user_id, pref_key) == "explicit":
                    continue

                self._store.set_preference(UserPreference(
                    user_id=user_id,
                    key=pref_key,
                    value=value,
                    source="inferred",
                    confidence=0.75,
                ))
                logger.debug(f"  Inferred preference: [{pref_key}={value}] for {user_id[:8]}...")

    # ------------------------------------------------------------------
    # Inject into prompt string
    # ------------------------------------------------------------------

    @staticmethod
    def inject_into_prompt(base_prompt: str, context: str) -> str:
        """
        Prepend personal context to an existing system prompt.
        If no context, returns the base prompt unchanged.
        """
        if not context:
            return base_prompt

        injection = (
            f"[Personal context for this user]\n"
            f"{context}\n"
            f"[Use the above context to personalise your answer where relevant. "
            f"Do not mention that you have personal context unless asked.]\n\n"
        )
        return injection + base_prompt
