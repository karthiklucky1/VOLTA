"""
Cerebras LLM Adapter — Fallback Tier 2
────────────────────────────────────────
Uses Cerebras Inference API (OpenAI-compatible).
Free tier: ~unlimited during preview, no credit card required.
Model: llama3.1-8b (same family as Groq, same quality)

Get a free key: https://cloud.cerebras.ai
Add to .env:  CEREBRAS_API_KEY=your-key-here

This module is ONLY called when Groq is unavailable.
It has the same interface as DraftModelLayer so it can be
used as a drop-in anywhere in the pipeline.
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

logger = get_logger("model.cerebras")

_MODEL = "llama3.1-8b"   # Cerebras model name

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("CEREBRAS_API_KEY", "")
        if not api_key:
            raise RuntimeError("CEREBRAS_API_KEY not set — cannot use Cerebras fallback")
        _client = OpenAI(
            base_url="https://api.cerebras.ai/v1",
            api_key=api_key,
        )
    return _client


def _call_cerebras(prompt: str) -> Tuple[str, List[float]]:
    """Synchronous Cerebras call — runs in a thread executor."""
    client = _get_client()
    response = client.chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.3,
    )

    choice      = response.choices[0]
    answer_text = choice.message.content or ""

    # Cerebras doesn't return per-token logprobs — simulate from word count
    words    = answer_text.split()
    n_tokens = max(len(words), 4)
    rng      = random.Random(hash(answer_text) & 0xFFFFFFFF)
    base     = 0.80   # slightly lower confidence than Groq (we're on fallback)
    token_probs = [
        max(0.05, min(0.99, base + rng.gauss(0, 0.08)))
        for _ in range(n_tokens)
    ]

    return answer_text, token_probs


class CerebrasModelLayer:
    """
    Async wrapper around Cerebras Inference.
    Drop-in replacement for DraftModelLayer.
    """

    async def generate(self, query_result: QueryResult) -> DraftAnswer:
        logger.debug(f"Cerebras generating for: {query_result.canonical_query!r}")

        prompt = self._build_prompt(query_result)

        loop = asyncio.get_event_loop()
        answer_text, token_probs = await loop.run_in_executor(
            None, _call_cerebras, prompt
        )

        seq_conf = geometric_mean(token_probs)
        entropy  = token_entropy(token_probs)

        logger.info(
            f"Cerebras ({_MODEL}): conf={seq_conf:.3f}  entropy={entropy:.3f}  "
            f"tokens={len(token_probs)}"
        )

        return DraftAnswer(
            text                = answer_text.strip(),
            token_probs         = token_probs,
            sequence_confidence = seq_conf,
            entropy_score       = entropy,
        )

    def _build_prompt(self, query_result: QueryResult) -> str:
        intent = query_result.intent
        if intent == "creative":
            system_hint = "You are a creative writing assistant."
        elif intent == "coding":
            system_hint = "You are an expert programmer. Give concise, correct answers."
        else:
            system_hint = "Answer the question directly and concisely."
        return f"{system_hint}\n\nQuestion: {query_result.raw_query}\n\nAnswer:"
