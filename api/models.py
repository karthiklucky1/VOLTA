"""
VOLTA API — Request / Response models
All Pydantic models used by the FastAPI routes.
"""
from __future__ import annotations

from typing import Any, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Inbound
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User query text")
    user_id: str = Field(default="anonymous", max_length=128)
    session_id: Optional[str] = Field(default=None, max_length=128)
    stream: bool = Field(default=False, description="Stream tokens via SSE")


class FeedbackRequest(BaseModel):
    query_id: str
    rating: int = Field(..., ge=-1, le=1, description="-1 = wrong, 0 = neutral, 1 = correct")
    comment: Optional[str] = Field(default=None, max_length=500)


class VerificationEvidenceInput(BaseModel):
    source: str = Field(..., min_length=1, max_length=256)
    value: Any
    timestamp: Optional[Any] = None
    source_trust: float = Field(..., ge=0.0, le=1.0)


class VerifyRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    evidence: List[VerificationEvidenceInput] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Outbound
# ---------------------------------------------------------------------------

class EvidenceItem(BaseModel):
    source: str
    text: str
    confidence: float


class QueryResponse(BaseModel):
    query_id: str
    query: str
    answer: str
    confidence: float
    state: str                              # VERIFIED | UPDATED | CONFLICTING | …
    answer_state: str = "unverified"
    response_mode: str = "factual"
    state_detail: Optional[str] = None
    publish_policy: Optional[str] = None
    trust_score: float
    fact_type: Optional[str] = None
    relation_type: Optional[str] = None
    cache_hit: bool = False
    cache_tier: Optional[str] = None       # exact | semantic | retrieval
    sources_used: List[str] = Field(default_factory=list)
    ignored_sources: List[str] = Field(default_factory=list)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    reasoning: Optional[str] = None
    recommendation: Optional[str] = None
    query_profile: dict[str, str] = Field(default_factory=dict)
    strategy: Optional[str] = None
    verification_summary: dict[str, Any] = Field(default_factory=dict)
    conflict_reason: Optional[str] = None
    warning_note: Optional[str] = None
    latency_ms: int = 0


class HealthResponse(BaseModel):
    status: str
    version: str
    embedding_backend: str
    rate_limiter: str
    cache_backend: str


class HistoryItem(BaseModel):
    query_id: str
    query: str
    answer: str
    state: str
    trust_score: float
    timestamp: str


class HistoryResponse(BaseModel):
    user_id: str
    items: List[HistoryItem]
    total: int


class VerifyResponse(BaseModel):
    answer: str
    confidence: float
    state: str
    sources_used: List[str]
    ignored_sources: List[str]
    reasoning: str
    recommendation: str


class AsyncQueryAccepted(BaseModel):
    answer_id: str
    query: str
    answer_state: str
    response_mode: str
    state_detail: str
    publish_policy: str
    verification_mode: str
    answer: str = ""
    trust_score: float = 0.0


class AnswerStatusResponse(BaseModel):
    answer_id: str
    query: str
    user_id: str
    answer_state: str
    response_mode: str
    state_detail: str
    publish_policy: str
    verification_mode: str
    answer: str
    trust_score: float
    fact_type: str = ""
    relation_type: str = ""
    reasoning: str = ""
    recommendation: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    error_text: str = ""
    created_at: float
    updated_at: float


class AnswerEventItem(BaseModel):
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: float


class AnswerEventListResponse(BaseModel):
    answer_id: str
    events: List[AnswerEventItem] = Field(default_factory=list)
