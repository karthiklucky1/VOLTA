"""
Draft Model Layer — LLM Fallback Chain
────────────────────────────────────────
Tier 1 — Groq       (llama-3.1-8b-instant)  fast, free 14k RPD
Tier 2 — Cerebras   (llama3.1-8b)           free preview, OpenAI-compat
Tier 3 — Mock       built-in, never fails    zero-dependency safety net

On failure at any tier:
  • AlertManager fires a Telegram message after 3 consecutive failures
  • Pipeline automatically continues on the next tier
  • You ALWAYS get an answer — even if all LLMs are unreachable

Requires at least one of:
  GROQ_API_KEY      https://console.groq.com    (free 14k calls/day)
  CEREBRAS_API_KEY  https://cloud.cerebras.ai   (free preview)

If neither key is set → Mock tier is used (useful for local dev/testing).
"""

from __future__ import annotations

import asyncio
import os
import random
from typing import List, Tuple

from openai import OpenAI

from utils.models import DraftAnswer, QueryResult
from utils.helpers import geometric_mean, token_entropy
from utils.logging import get_logger
from alerts.telegram import ALERT_MANAGER, send_alert

logger = get_logger("model.draft")

# ---------------------------------------------------------------------------
# Tier 1 — Groq
# ---------------------------------------------------------------------------

_GROQ_MODEL = "llama-3.1-8b-instant"
_groq_client: OpenAI | None = None


def _get_groq_client() -> OpenAI:
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set")
        _groq_client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
        )
    return _groq_client


def _call_groq(prompt: str) -> Tuple[str, List[float]]:
    client = _get_groq_client()
    response = client.chat.completions.create(
        model=_GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.3,
    )
    answer_text = response.choices[0].message.content or ""
    token_probs = _simulate_probs(answer_text, base=0.82)
    return answer_text, token_probs


# ---------------------------------------------------------------------------
# Tier 2 — Cerebras
# ---------------------------------------------------------------------------

_CEREBRAS_MODEL = "llama3.1-8b"
_cerebras_client: OpenAI | None = None


def _get_cerebras_client() -> OpenAI:
    global _cerebras_client
    if _cerebras_client is None:
        api_key = os.getenv("CEREBRAS_API_KEY", "")
        if not api_key:
            raise RuntimeError("CEREBRAS_API_KEY not set")
        _cerebras_client = OpenAI(
            base_url="https://api.cerebras.ai/v1",
            api_key=api_key,
        )
    return _cerebras_client


def _call_cerebras(prompt: str) -> Tuple[str, List[float]]:
    client = _get_cerebras_client()
    response = client.chat.completions.create(
        model=_CEREBRAS_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.3,
    )
    answer_text = response.choices[0].message.content or ""
    token_probs = _simulate_probs(answer_text, base=0.78)  # slightly lower — we're on fallback
    return answer_text, token_probs


# ---------------------------------------------------------------------------
# Tier 3 — Mock (always available, zero dependencies)
# ---------------------------------------------------------------------------

_MOCK_ANSWERS = {
    "creative":      "Here's a creative take on your request — note this is a fallback response while the primary LLM recovers.",
    "coding":        "# Fallback response\n# Primary LLM is temporarily unavailable.\n# Please retry in a moment.",
    "conversational":"I'm here! My primary language model is temporarily unavailable, but I'll be back shortly.",
    "default":       "I'm unable to generate a full answer right now — my primary LLM is temporarily unavailable. Please try again in a moment.",
}


def _call_mock(query_result: QueryResult) -> Tuple[str, List[float]]:
    answer_text = _MOCK_ANSWERS.get(query_result.intent, _MOCK_ANSWERS["default"])
    token_probs = _simulate_probs(answer_text, base=0.50)  # low confidence — it's a mock
    return answer_text, token_probs


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _simulate_probs(text: str, base: float = 0.80) -> List[float]:
    """Simulate per-token probabilities from word count (no real logprobs available)."""
    words    = text.split()
    n_tokens = max(len(words), 4)
    rng      = random.Random(hash(text) & 0xFFFFFFFF)
    return [
        max(0.05, min(0.99, base + rng.gauss(0, 0.08)))
        for _ in range(n_tokens)
    ]


# ---------------------------------------------------------------------------
# Prompt builder (shared across all tiers)
# ---------------------------------------------------------------------------

def _build_prompt(query_result: QueryResult) -> str:
    intent = query_result.intent
    if intent == "creative":
        system_hint = "You are a creative writing assistant."
    elif intent == "coding":
        system_hint = "You are an expert programmer. Give concise, correct answers."
    elif intent == "personal":
        system_hint = "You are a helpful wellness advisor. Give safe, general guidance."
    else:
        system_hint = "Answer the question directly and concisely."
    return f"{system_hint}\n\nQuestion: {query_result.raw_query}\n\nAnswer:"


# ---------------------------------------------------------------------------
# DraftModelLayer — the fallback chain
# ---------------------------------------------------------------------------

class DraftModelLayer:
    """
    Async wrapper that tries Groq → Cerebras → Mock in order.
    Same interface as the old single-tier model — drop-in for the pipeline.

    The AlertManager fires a Telegram message after 3 consecutive failures
    on any tier, but never lets a failure bubble up to the caller.
    """

    async def generate(self, query_result: QueryResult) -> DraftAnswer:
        prompt   = _build_prompt(query_result)
        loop     = asyncio.get_event_loop()
        # Capture error messages across scopes so the CRITICAL alert can include both
        groq_err_msg:     str = ""
        cerebras_err_msg: str = ""

        # ── Tier 1: Groq ────────────────────────────────────────────────
        try:
            answer_text, token_probs = await loop.run_in_executor(
                None, _call_groq, prompt
            )
            ALERT_MANAGER.record_success("groq")
            logger.info(f"Groq ({_GROQ_MODEL}): answered ({len(token_probs)} tokens)")
            return self._make_answer(answer_text, token_probs)

        except Exception as groq_err:
            groq_err_msg = str(groq_err)
            ALERT_MANAGER.record_failure("groq", groq_err_msg)
            logger.warning(f"Groq failed → trying Cerebras.  Error: {groq_err_msg}")

        # ── Tier 2: Cerebras ────────────────────────────────────────────
        try:
            answer_text, token_probs = await loop.run_in_executor(
                None, _call_cerebras, prompt
            )
            ALERT_MANAGER.record_success("cerebras")
            logger.info(f"Cerebras ({_CEREBRAS_MODEL}): answered ({len(token_probs)} tokens)")
            return self._make_answer(answer_text, token_probs)

        except Exception as cerebras_err:
            cerebras_err_msg = str(cerebras_err)
            ALERT_MANAGER.record_failure("cerebras", cerebras_err_msg)
            logger.warning(f"Cerebras failed → falling back to mock.  Error: {cerebras_err_msg}")

            # Fire a CRITICAL alert when both tiers are down together
            if ALERT_MANAGER.failure_count("groq") >= 3 and ALERT_MANAGER.failure_count("cerebras") >= 3:
                send_alert(
                    level     = "CRITICAL",
                    component = "llm_chain",
                    message   = "Both Groq AND Cerebras are unreachable — serving mock responses",
                    context   = f"Groq: {groq_err_msg}\nCerebras: {cerebras_err_msg}",
                )

        # ── Tier 3: Mock (never fails) ───────────────────────────────────
        logger.error("All LLM tiers failed — using mock response")
        answer_text, token_probs = _call_mock(query_result)
        return self._make_answer(answer_text, token_probs)

    @staticmethod
    def _make_answer(answer_text: str, token_probs: List[float]) -> DraftAnswer:
        seq_conf = geometric_mean(token_probs)
        entropy  = token_entropy(token_probs)
        logger.debug(f"  conf={seq_conf:.3f}  entropy={entropy:.3f}  preview: {answer_text[:60]!r}")
        return DraftAnswer(
            text                = answer_text.strip(),
            token_probs         = token_probs,
            sequence_confidence = seq_conf,
            entropy_score       = entropy,
        )
