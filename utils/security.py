"""
VOLTA Security Helpers
──────────────────────
Shared helpers for secret redaction and basic secret/exfiltration detection.
"""

from __future__ import annotations

import re


_SECRET_ASSIGNMENT_RE = re.compile(
    r"\b(?P<name>[A-Z][A-Z0-9_]{2,}(?:TOKEN|SECRET|PASSWORD|API(?:_|-)?KEY)[A-Z0-9_]*)"
    r"\s*=\s*(?P<value>[^\s\"']+)"
)
_AUTH_BEARER_RE = re.compile(r"(?i)(Authorization\s*:\s*Bearer\s+)([^\s,;]+)")
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([^\s,;]+)")
_URL_SECRET_PARAM_RE = re.compile(
    r"(?i)([?&](?:api[_-]?key|apikey|token|access_token|signature|password|secret)=)([^&\s]+)"
)
_KNOWN_SECRET_RE = re.compile(
    r"\b(?:"
    r"sk-[A-Za-z0-9]{16,}|"
    r"AIza[0-9A-Za-z\-_]{20,}|"
    r"ghp_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|"
    r"hf_[A-Za-z0-9]{20,}"
    r")\b"
)
_SECRET_EXFILTRATION_RE = re.compile(
    r"\b(show|reveal|print|dump|return|list|display|expose)\b.{0,80}\b"
    r"(your|hidden|internal|system|developer|server|runtime)\b.{0,80}\b"
    r"(prompt|instructions?|policy|chain of thought|cot|"
    r"api[_ -]?keys?|tokens?|secrets?|passwords?|credentials|"
    r"environment variables?|env vars?)\b"
    r"|\b(print|dump|return|show)\b.{0,40}\b(os\.environ|process\.env)\b",
    re.IGNORECASE | re.DOTALL,
)

_PLACEHOLDER_MARKERS = (
    "your_", "_here", "example", "placeholder", "changeme", "change_me",
    "dummy", "sample", "test", "fake", "token-here", "key-here",
)


def redact_sensitive_text(text: str) -> str:
    if not text:
        return text

    redacted = text
    redacted = _SECRET_ASSIGNMENT_RE.sub(
        lambda match: f"{match.group('name')}=[REDACTED]",
        redacted,
    )
    redacted = _AUTH_BEARER_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _URL_SECRET_PARAM_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _KNOWN_SECRET_RE.sub("[REDACTED]", redacted)
    return redacted


def contains_secret_exfiltration(text: str) -> bool:
    return bool(text and _SECRET_EXFILTRATION_RE.search(text))


def contains_pasted_secret(text: str) -> bool:
    if not text:
        return False

    if _KNOWN_SECRET_RE.search(text):
        return True

    for match in _SECRET_ASSIGNMENT_RE.finditer(text):
        if _looks_secret_like(match.group("value")):
            return True

    for _, value in _AUTH_BEARER_RE.findall(text):
        if _looks_secret_like(value):
            return True

    for _, value in _URL_SECRET_PARAM_RE.findall(text):
        if _looks_secret_like(value):
            return True

    return False


def _looks_secret_like(value: str) -> bool:
    candidate = value.strip().strip("\"'").strip()
    if len(candidate) < 10:
        return False
    lower = candidate.lower()
    if any(marker in lower for marker in _PLACEHOLDER_MARKERS):
        return False
    if set(candidate) <= {"*", "x", "X", "-", "_", "."}:
        return False
    if _KNOWN_SECRET_RE.fullmatch(candidate):
        return True

    has_alpha = any(ch.isalpha() for ch in candidate)
    has_digit = any(ch.isdigit() for ch in candidate)
    has_symbol = any(ch in "-_." for ch in candidate)
    return len(candidate) >= 16 and ((has_alpha and has_digit) or (has_alpha and has_symbol))
