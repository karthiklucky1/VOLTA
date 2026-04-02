"""
VOLTA FastAPI Server
────────────────────
Wraps the VOLTA pipeline in a production-ready REST API.

Endpoints:
  POST /query          — run a query through the full pipeline
  GET  /health         — liveness + component status
  POST /feedback       — thumbs up / down on an answer
  GET  /history/{uid}  — recent queries for a user
  GET  /metrics        — Prometheus-style counters (plain text)

Run locally:
  uvicorn api.server:app --reload --port 8000

Run in production:
  uvicorn api.server:app --host 0.0.0.0 --port 8000 --workers 4
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse

from api.answer_store import AnswerStateStore
from api.dependencies import get_pipeline
from api.models import (
    AnswerEventItem,
    AnswerEventListResponse,
    AnswerStatusResponse,
    AsyncQueryAccepted,
    EvidenceItem,
    FeedbackRequest,
    HealthResponse,
    HistoryResponse,
    QueryRequest,
    QueryResponse,
    VerifyRequest,
    VerifyResponse,
)
from pipeline import VOLTAPipeline
from utils.embeddings import backend as embedding_backend
from utils.logging import get_logger
from utils.metrics import OBSERVABILITY
from config import CONFIG
from verification.truth_engine import TruthEngine
from verification.policy import POLICY_ENGINE, PublishPolicy

logger = get_logger("api.server")
_truth_engine = TruthEngine()
_answer_store = AnswerStateStore(CONFIG.state_store_path)
_async_tasks: dict[str, asyncio.Task] = {}


def _dedupe_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(text)
    return ordered


def _default_reasoning(state: str, sources_used: list[str], ignored_sources: list[str]) -> str:
    if state == "VERIFIED" and sources_used:
        return (
            f"Verified using {len(sources_used)} supporting source"
            f"{'s' if len(sources_used) != 1 else ''}."
        )
    if state == "UPDATED" and sources_used:
        return (
            f"Updated from verified evidence gathered from {len(sources_used)} source"
            f"{'s' if len(sources_used) != 1 else ''}."
        )
    if state == "CONFLICTING":
        return "The available evidence conflicts across sources."
    if state in {"LOW_CONFIDENCE", "UNABLE_TO_VERIFY", "UNVERIFIED"}:
        return "Available evidence was incomplete, weak, or not conclusive enough to verify."
    if ignored_sources:
        return (
            f"Used stronger evidence and ignored {len(ignored_sources)} weaker or outlier source"
            f"{'s' if len(ignored_sources) != 1 else ''}."
        )
    return "VOLTA returned a trust-aware response based on the available evidence."


def _default_recommendation(state: str) -> str:
    if state == "VERIFIED":
        return "Safe to rely on this information."
    if state == "UPDATED":
        return "Use this corrected answer instead of the original draft."
    if state == "CONFLICTING":
        return "Check the cited sources before relying on this information."
    if state == "SPECULATIVE":
        return "Treat this as informed reasoning, not a verified fact."
    if state == "GENERATED":
        return "Treat this as generated content rather than factual verification."
    return "Treat this as unverified until stronger evidence is available."


def _intent_type_from_query_result(qr) -> str:
    if not qr:
        return "unknown"
    if qr.intent == "creative" or qr.query_class == "creative":
        return "creative"
    if qr.user_goal in {"decide", "compare"} or qr.answer_modality == "recommendation":
        return "decision"
    if qr.answer_modality == "explanation" or qr.query_class == "reasoning":
        return "exploratory"
    return "factual"


def _time_sensitivity_from_query_result(qr) -> str:
    if not qr:
        return "unknown"
    if qr.verifiability == "current_state" or qr.fact_type in {"market", "sports_live"}:
        return "real-time"
    if qr.time_sensitive == "current" or qr.fact_type == "news_live" or qr.verifiability == "historical":
        return "recent"
    return "static"


def _strategy_from_query_result(qr) -> str:
    if not qr:
        return "default_verification"
    intent_type = _intent_type_from_query_result(qr)
    time_sensitivity = _time_sensitivity_from_query_result(qr)
    if intent_type == "creative":
        return "llm_only"
    if time_sensitivity == "real-time" or qr.risk_level == "high":
        return "strict_verification"
    if intent_type == "decision":
        return "multi_source_reasoning"
    if intent_type == "exploratory":
        return "aggregation_mode"
    return "default_verification"


def _uncertainty_type_from_state(state: str, sources_used: list[str]) -> str:
    if state == "CONFLICTING":
        return "conflict"
    if state in {"LOW_CONFIDENCE", "UNABLE_TO_VERIFY", "UNVERIFIED"}:
        return "ambiguous" if sources_used else "unknown"
    if state in {"VERIFIED", "UPDATED", "GUIDELINE_ALIGNED", "REASONING_SHOWN"}:
        return "stable"
    return "unknown"


def _query_profile_payload(qr, state: str, sources_used: list[str]) -> dict[str, str]:
    if not qr:
        return {}
    return {
        "intent_type": _intent_type_from_query_result(qr),
        "domain": qr.domain or "general",
        "time_sensitivity": _time_sensitivity_from_query_result(qr),
        "risk_level": qr.risk_level or "low",
        "uncertainty_type": _uncertainty_type_from_state(state, sources_used),
        "answer_type": qr.answer_type or "unknown",
    }


def _verification_summary_payload(
    *,
    evidence_items: list[EvidenceItem],
    sources_used: list[str],
    ignored_sources: list[str],
    cache_hit: bool,
) -> dict[str, object]:
    return {
        "evidence_count": len(evidence_items),
        "supporting_source_count": len(sources_used),
        "ignored_source_count": len(ignored_sources),
        "cache_hit": cache_hit,
        "source_confidences": [
            {"source": item.source, "confidence": item.confidence}
            for item in evidence_items
        ],
    }


def _state_value(decision) -> str:
    return decision.state.value if hasattr(decision.state, "value") else str(decision.state)


def _answer_state_value(decision) -> str:
    state = getattr(decision, "answer_state", None)
    return state.value if hasattr(state, "value") else str(state or "unverified")


def _response_mode_value(decision) -> str:
    mode = getattr(decision, "response_mode", None)
    return mode.value if hasattr(mode, "value") else str(mode or "factual")


def _initial_response_mode(query_result) -> str:
    if not query_result:
        return "factual"
    if query_result.verifiability == "speculative":
        return "speculative"
    if query_result.verifiability == "analytical" or query_result.query_class == "reasoning":
        return "reasoned"
    return "factual"


def _build_query_response(
    *,
    query_id: str,
    query: str,
    result,
    latency_ms: int,
) -> QueryResponse:
    decision = result.decision
    qr = result.query_result
    evidence_items = [
        EvidenceItem(
            source=e.source,
            text=e.evidence_text[:400],
            confidence=round(e.confidence, 3),
        )
        for e in (decision.evidence_used or [])
    ]
    audit = result.audit_report
    sources_used = _dedupe_strings(
        audit.sources_used if audit and audit.sources_used
        else [e.source for e in (decision.evidence_used or [])]
    )
    ignored_sources = _dedupe_strings(
        audit.ignored_sources if audit and audit.ignored_sources
        else (decision.ignored_sources or [])
    )
    state_value = _state_value(decision)
    reasoning = (
        (audit.audit_note if audit and audit.audit_note else None)
        or decision.reasoning
        or decision.conflict_reason
        or decision.warning_note
        or _default_reasoning(state_value, sources_used, ignored_sources)
    )
    recommendation = decision.recommendation or _default_recommendation(state_value)

    return QueryResponse(
        query_id=query_id,
        query=query,
        answer=decision.final_answer or "",
        confidence=round(decision.trust_score, 3),
        state=state_value,
        answer_state=_answer_state_value(decision),
        response_mode=_response_mode_value(decision),
        state_detail=getattr(decision, "state_detail", None) or state_value,
        publish_policy="immediate",
        trust_score=round(decision.trust_score, 3),
        fact_type=qr.fact_type if qr else None,
        relation_type=qr.relation_type if qr else None,
        cache_hit=result.served_from_cache,
        cache_tier=result.cache_tier if result.served_from_cache else None,
        sources_used=sources_used,
        ignored_sources=ignored_sources,
        evidence=evidence_items,
        reasoning=reasoning,
        recommendation=recommendation,
        query_profile=_query_profile_payload(qr, state_value, sources_used),
        strategy=_strategy_from_query_result(qr),
        verification_summary=_verification_summary_payload(
            evidence_items=evidence_items,
            sources_used=sources_used,
            ignored_sources=ignored_sources,
            cache_hit=result.served_from_cache,
        ),
        conflict_reason=decision.conflict_reason,
        warning_note=decision.warning_note,
        latency_ms=latency_ms,
    )

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """Warm up the pipeline on startup so the first request is not slow."""
    logger.info("VOLTA API starting up — warming pipeline …")
    pipeline = get_pipeline()
    app.state.worker_semaphore = asyncio.Semaphore(CONFIG.async_worker_max_concurrency)
    logger.info("VOLTA API ready.")
    yield
    logger.info("VOLTA API shutting down.")


app = FastAPI(
    title="VOLTA API",
    description="Verification-Orchestrated LLM Architecture — REST interface",
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS — allow any origin in dev; tighten in production via env var
# ---------------------------------------------------------------------------

import os as _os
_CORS_ORIGINS = _os.getenv("VOLTA_CORS_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request timing middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def add_latency_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    response.headers["X-Latency-Ms"] = str(latency_ms)
    return response


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

import os as _os2
_FAVICON_PATH = _os2.path.join(_os2.path.dirname(__file__), "..", "ui", "public", "favicon.ico")

@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="http://localhost:3000", status_code=302)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    if _os2.path.isfile(_FAVICON_PATH):
        return FileResponse(_FAVICON_PATH, media_type="image/x-icon")
    return JSONResponse(status_code=204, content=None)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(pipeline: VOLTAPipeline = Depends(get_pipeline)) -> HealthResponse:
    """Liveness check — returns component status."""
    rate_limiter_type = type(pipeline.rate_limiter).__name__
    cache_type = type(pipeline.cache._shared_exact).__name__ if pipeline.cache._shared_exact else "InMemory"
    return HealthResponse(
        status="ok",
        version="1.0.0",
        embedding_backend=embedding_backend(),
        rate_limiter=rate_limiter_type,
        cache_backend=cache_type,
    )


@app.post("/query", response_model=QueryResponse, tags=["core"])
async def query(
    req: QueryRequest,
    pipeline: VOLTAPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """
    Run a query through the full VOLTA pipeline.

    Returns the verified answer with state, trust score, and evidence.
    """
    if not req.query.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query cannot be empty")

    query_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    try:
        result = await pipeline.run(
            raw_query=req.query,
            user_id=req.user_id,
        )
    except Exception as exc:
        logger.error(f"Pipeline error for query_id={query_id}: {exc}", exc_info=True)
        OBSERVABILITY.incr("api.query.error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Pipeline error — please try again",
        )

    latency_ms = int((time.perf_counter() - t0) * 1000)
    OBSERVABILITY.incr("api.query.total")
    return _build_query_response(
        query_id=query_id,
        query=req.query,
        result=result,
        latency_ms=latency_ms,
    )


async def _run_async_query(
    *,
    answer_id: str,
    req: QueryRequest,
    pipeline: VOLTAPipeline,
) -> None:
    async with app.state.worker_semaphore:
        _answer_store.update_answer(
            answer_id,
            answer_state="checking",
            state_detail="checking",
        )
        _answer_store.append_event(answer_id, "checking", {"status": "verification_started"})
        started = time.perf_counter()
        try:
            result = await pipeline.run(raw_query=req.query, user_id=req.user_id)
            response = _build_query_response(
                query_id=answer_id,
                query=req.query,
                result=result,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
            _answer_store.update_answer(
                answer_id,
                answer_state=response.answer_state,
                response_mode=response.response_mode,
                state_detail=response.state_detail or response.state,
                verification_mode=result.verification_mode.value,
                answer=response.answer,
                trust_score=response.trust_score,
                fact_type=response.fact_type or "",
                relation_type=response.relation_type or "",
                reasoning=response.reasoning or "",
                recommendation=response.recommendation or "",
                metadata={
                    "query_profile": response.query_profile,
                    "verification_summary": response.verification_summary,
                    "sources_used": response.sources_used,
                    "ignored_sources": response.ignored_sources,
                    "cache_hit": response.cache_hit,
                    "cache_tier": response.cache_tier,
                    "conflict_reason": response.conflict_reason,
                    "warning_note": response.warning_note,
                    "latency_ms": response.latency_ms,
                },
                error_text="",
            )
            _answer_store.append_event(
                answer_id,
                "completed",
                {
                    "state": response.state,
                    "answer_state": response.answer_state,
                    "response_mode": response.response_mode,
                    "trust_score": response.trust_score,
                },
            )
        except Exception as exc:
            logger.error(f"Async pipeline error for answer_id={answer_id}: {exc}", exc_info=True)
            _answer_store.update_answer(
                answer_id,
                answer_state="unverified",
                state_detail="error",
                error_text=str(exc),
            )
            _answer_store.append_event(
                answer_id,
                "failed",
                {"error": str(exc)},
            )


@app.post("/query_async", response_model=AsyncQueryAccepted, tags=["core"])
async def query_async(
    req: QueryRequest,
    pipeline: VOLTAPipeline = Depends(get_pipeline),
) -> AsyncQueryAccepted:
    if not req.query.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query cannot be empty")

    answer_id = str(uuid.uuid4())
    qr = pipeline.query_layer.process(req.query)
    cached_entry = pipeline.cache.peek_exact(qr)
    policy = POLICY_ENGINE.pre_decide(qr, cached_entry)

    draft_text = ""
    draft_trust = 0.0
    initial_state = "checking"
    if policy.publish_policy == PublishPolicy.SHOW_DRAFT:
        try:
            draft = await pipeline._generate_with_consensus(qr, "")
            draft_text = draft.text
            draft_trust = round(POLICY_ENGINE.calibrated_confidence(draft), 3)
            initial_state = "draft"
        except Exception as exc:
            logger.warning(f"Initial draft generation failed for answer_id={answer_id}: {exc}")

    _answer_store.create_answer(
        answer_id=answer_id,
        query=req.query,
        user_id=req.user_id,
        answer_state=initial_state,
        response_mode=_initial_response_mode(qr),
        state_detail=initial_state,
        publish_policy=policy.publish_policy.value,
        verification_mode=policy.mode.value,
        answer=draft_text,
        trust_score=draft_trust,
        fact_type=qr.fact_type,
        relation_type=qr.relation_type,
        metadata={
            "policy_reasons": policy.reasons,
            "query_profile": _query_profile_payload(qr, "UNVERIFIED", []),
        },
    )
    _answer_store.append_event(
        answer_id,
        "created",
        {
            "answer_state": initial_state,
            "publish_policy": policy.publish_policy.value,
            "verification_mode": policy.mode.value,
            "policy_reasons": policy.reasons,
        },
    )
    if draft_text:
        _answer_store.append_event(
            answer_id,
            "draft_generated",
            {"answer": draft_text, "trust_score": draft_trust},
        )

    task = asyncio.create_task(_run_async_query(answer_id=answer_id, req=req, pipeline=pipeline))
    _async_tasks[answer_id] = task
    task.add_done_callback(lambda _: _async_tasks.pop(answer_id, None))

    return AsyncQueryAccepted(
        answer_id=answer_id,
        query=req.query,
        answer_state=initial_state,
        response_mode=_initial_response_mode(qr),
        state_detail=initial_state,
        publish_policy=policy.publish_policy.value,
        verification_mode=policy.mode.value,
        answer=draft_text,
        trust_score=draft_trust,
    )


@app.get("/answers/{answer_id}", response_model=AnswerStatusResponse, tags=["core"])
async def answer_status(answer_id: str) -> AnswerStatusResponse:
    record = _answer_store.get_answer(answer_id)
    if record is None:
        raise HTTPException(status_code=404, detail="answer_id not found")
    return AnswerStatusResponse(**record)


@app.get("/answers/{answer_id}/events", response_model=AnswerEventListResponse, tags=["core"])
async def answer_events(answer_id: str) -> AnswerEventListResponse:
    record = _answer_store.get_answer(answer_id)
    if record is None:
        raise HTTPException(status_code=404, detail="answer_id not found")
    events = [AnswerEventItem(**event) for event in _answer_store.get_events(answer_id)]
    return AnswerEventListResponse(answer_id=answer_id, events=events)


@app.post("/verify", response_model=VerifyResponse, tags=["core"])
async def verify(req: VerifyRequest) -> VerifyResponse:
    """
    Deterministic structured-evidence verifier.

    Accepts a raw query plus an evidence array and returns a trust-aware JSON
    verdict without going through the full VOLTA agent pipeline.
    """
    if not req.query.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query cannot be empty")

    try:
        evidence = [
            item.model_dump() if hasattr(item, "model_dump") else item.dict()
            for item in req.evidence
        ]
        result = _truth_engine.verify(req.query, evidence)
    except Exception as exc:
        logger.error(f"Truth engine error: {exc}", exc_info=True)
        OBSERVABILITY.incr("api.verify.error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Truth engine error — please try again",
        )

    OBSERVABILITY.incr("api.verify.total")
    return VerifyResponse(**result)


@app.post("/feedback", tags=["core"])
async def feedback(
    req: FeedbackRequest,
    pipeline: VOLTAPipeline = Depends(get_pipeline),
) -> JSONResponse:
    """Record user feedback (thumbs up/down) on a query answer."""
    from utils.models import FeedbackRecord
    try:
        record = FeedbackRecord(
            query          = req.query_id,
            canonical_query= req.query_id,
            draft_answer   = "",
            verified_answer= "",
            was_corrected  = req.rating < 0,
            decision_state = "FEEDBACK",
            user_id        = "api",
            user_feedback  = str(req.rating),
            feedback_note  = req.comment or "",
        )
        pipeline.feedback.log(record)
        OBSERVABILITY.incr("api.feedback.total", rating=str(req.rating))
        return JSONResponse({"status": "recorded"})
    except Exception as exc:
        logger.warning(f"Feedback record failed: {exc}")
        raise HTTPException(status_code=500, detail="Failed to record feedback")


@app.get("/history/{user_id}", response_model=HistoryResponse, tags=["core"])
async def history(
    user_id: str,
    limit: int = 20,
    pipeline: VOLTAPipeline = Depends(get_pipeline),
) -> HistoryResponse:
    """
    Return the most recent queries for a given user_id.
    Reads from the JSONL feedback store — most recent entries first.
    """
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 100")

    import json as _json
    import os as _os
    from api.models import HistoryItem

    path = CONFIG.feedback_store_path
    items: list = []
    if _os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                lines = fh.readlines()
            # Scan from end for most-recent entries
            for line in reversed(lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = _json.loads(line)
                except _json.JSONDecodeError:
                    continue
                if rec.get("user_id") != user_id:
                    continue
                items.append(HistoryItem(
                    query_id    = rec.get("canonical_query", "")[:64],
                    query       = rec.get("query", ""),
                    answer      = rec.get("final_answer", ""),
                    state       = rec.get("decision_state", "UNKNOWN"),
                    trust_score = float(rec.get("trust_score", 0.0)),
                    timestamp   = rec.get("timestamp", ""),
                ))
                if len(items) >= limit:
                    break
        except Exception as exc:
            logger.warning(f"History read failed for user={user_id}: {exc}")

    return HistoryResponse(user_id=user_id, items=items, total=len(items))


@app.get("/metrics", tags=["ops"], response_class=PlainTextResponse)
async def metrics() -> str:
    """
    Prometheus-compatible plain-text metrics.
    Mount a real prometheus_client exporter here in production.
    """
    counters = OBSERVABILITY.snapshot().get("counters", {})
    lines = ["# VOLTA internal counters"]
    for key, value in sorted(counters.items()):
        safe_key = key.replace(".", "_").replace("-", "_")
        lines.append(f"volta_{safe_key} {value}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Global exception handler — never leak tracebacks to clients
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
    OBSERVABILITY.incr("api.unhandled_exception")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )
