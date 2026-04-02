"""
VOLTA API — Shared FastAPI dependencies
Provides a single shared Pipeline instance (and later: auth, DB session, etc.)
"""
from __future__ import annotations

from functools import lru_cache
from pipeline import VOLTAPipeline


@lru_cache(maxsize=1)
def get_pipeline() -> VOLTAPipeline:
    """
    Single pipeline instance shared across all workers in the same process.
    lru_cache ensures it is initialised only once even under concurrent startup.
    """
    return VOLTAPipeline()
