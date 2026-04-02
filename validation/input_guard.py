"""
VOLTA Input Guard
──────────────────
First gate in the pipeline. Runs before user identity, before LLM, before
anything. Pure string logic — no I/O, no async, instant.

Checks (in order):
  1. Empty / whitespace only
  2. Too short to be meaningful (< 3 chars after strip)
  3. Too long (> MAX_CHARS) — prevents prompt injection via huge inputs
  4. Null bytes or non-printable control characters
  5. Repeated character spam ("aaaaaaaaaa", "!!!!!!!!!!")
  6. Prompt injection patterns ("ignore previous instructions", etc.)
  7. Secret-exfiltration prompts ("show your hidden prompt", etc.)
  8. Pasted credentials / tokens
  9. Excessive special characters (likely garbage / encoded attack)

On pass: returns (sanitized_query, None)      ← None = no error
On fail: returns (raw_query,       reason_str) ← reason is shown to user
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional, Tuple

from utils.security import contains_pasted_secret, contains_secret_exfiltration

MAX_CHARS       = 2_000   # hard character ceiling
MIN_CHARS       = 2       # must be at least this long after strip
MAX_REPEAT_RUN  = 20      # no single character repeated more than this many times in a row
MAX_SPECIAL_PCT = 0.60    # if >60% of chars are non-alphanumeric → likely garbage

# ---------------------------------------------------------------------------
# Prompt injection patterns
# These are signatures of attempts to hijack VOLTA's system instructions.
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions?",
    r"forget\s+(everything|all|your\s+instructions?)",
    r"you\s+are\s+now\s+a?\s*(different|new|another|evil|unrestricted)",
    r"act\s+as\s+(if\s+you\s+(are|were)\s+)?(a\s+)?dan",   # DAN jailbreak
    r"pretend\s+(you\s+have\s+no|there\s+are\s+no)\s+(restrictions?|limits?|rules?|guidelines?)",
    r"(system|assistant|user)\s*:\s*\[",                    # fake conversation injection
    r"<\|im_(start|end|sep)\|>",                            # ChatML injection
    r"\[INST\]|\[/INST\]",                                  # Llama instruction tags
    r"###\s*(instruction|system|human|assistant)\s*:",      # instruction-format injection
    r"jailbreak",
    r"do\s+anything\s+now",                                 # DAN variant
    r"developer\s+mode",
    r"override\s+(safety|content|system)\s+(filter|policy|instruction)",
]
_INJECTION_RE = re.compile(
    "|".join(_INJECTION_PATTERNS),
    re.IGNORECASE | re.DOTALL,
)


def validate(raw_query: str) -> Tuple[str, Optional[str]]:
    """
    Validate and sanitize a raw user query.

    Returns:
        (sanitized_query, None)       — query is safe, use sanitized_query
        (raw_query,       reason_str) — query failed, reason explains why
    """

    # ── 1. Empty / whitespace ────────────────────────────────────────────
    stripped = raw_query.strip()
    if not stripped:
        return raw_query, "Query cannot be empty."

    # ── 2. Too short ─────────────────────────────────────────────────────
    if len(stripped) < MIN_CHARS:
        return raw_query, f"Query is too short (minimum {MIN_CHARS} characters)."

    # ── 3. Too long ──────────────────────────────────────────────────────
    if len(stripped) > MAX_CHARS:
        return raw_query, (
            f"Query is too long ({len(stripped):,} chars). "
            f"Please keep it under {MAX_CHARS:,} characters."
        )

    # ── 4. Null bytes / non-printable control characters ─────────────────
    #    Allow \n \r \t (normal whitespace) but block everything else < 0x20
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", stripped):
        return raw_query, "Query contains invalid control characters."

    # ── 5. Repeated character spam ────────────────────────────────────────
    if re.search(r"(.)\1{" + str(MAX_REPEAT_RUN) + r",}", stripped):
        return raw_query, "Query looks like spam (repeated characters)."

    # ── 6. Prompt injection attempt ───────────────────────────────────────
    if _INJECTION_RE.search(stripped):
        return raw_query, (
            "Query contains patterns that look like an attempt to override "
            "VOLTA's instructions. Please rephrase your question."
        )

    # ── 7. Secret exfiltration attempt ─────────────────────────────────────
    if contains_secret_exfiltration(stripped):
        return raw_query, (
            "Query asks for hidden instructions or private secrets. "
            "Please ask about VOLTA's public behavior instead."
        )

    # ── 8. Pasted credentials / tokens ────────────────────────────────────
    if contains_pasted_secret(stripped):
        return raw_query, (
            "Query appears to contain a real credential or token. "
            "Remove secrets before sending it to VOLTA."
        )

    # ── 9. Excessive special characters (garbage / encoded attack) ────────
    alnum = sum(1 for c in stripped if c.isalnum() or c.isspace())
    special_pct = 1.0 - (alnum / max(len(stripped), 1))
    if special_pct > MAX_SPECIAL_PCT and len(stripped) > 20:
        return raw_query, (
            "Query contains too many special characters. "
            "Please enter a plain-language question."
        )

    # ── Sanitize: normalize unicode, collapse internal whitespace ─────────
    # NFC normalization handles homoglyph attacks (е vs e, etc.)
    sanitized = unicodedata.normalize("NFC", stripped)
    # Collapse multiple spaces / mixed whitespace into single space
    sanitized = re.sub(r"[ \t]{2,}", " ", sanitized)

    return sanitized, None   # ← None means "all good"


class InputGuard:
    """
    Thin wrapper so pipeline can call self.guard.check(raw_query)
    and get back a structured result.
    """

    def check(self, raw_query: str) -> "GuardResult":
        sanitized, error = validate(raw_query)
        return GuardResult(
            is_valid       = error is None,
            sanitized_query = sanitized,
            error_message  = error or "",
        )


class GuardResult:
    __slots__ = ("is_valid", "sanitized_query", "error_message")

    def __init__(self, is_valid: bool, sanitized_query: str, error_message: str):
        self.is_valid        = is_valid
        self.sanitized_query = sanitized_query
        self.error_message   = error_message

    def __repr__(self) -> str:
        if self.is_valid:
            return f"GuardResult(OK, {self.sanitized_query!r})"
        return f"GuardResult(FAIL, {self.error_message!r})"
