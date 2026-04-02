"""
Shared data models used across all VOLTA layers.
These are the contracts between modules — never mix layers by importing
layer-specific logic here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Query Understanding
# ---------------------------------------------------------------------------

@dataclass
class QueryResult:
    """Output of the Query Understanding Layer."""
    raw_query: str
    intent: str                  # factual | opinion | multi_hop | creative
    time_sensitive: str          # current | static | unknown
    entities: List[str]
    canonical_query: str
    fact_type: str               # political | sports | market | scientific |
                                 # historical | technology | opinion
    query_class: str = "factual_static"  # factual_static | factual_dynamic | opinion | reasoning | code | personal | creative
    relation_type: str = "unknown"       # org_leader | org_founder | capital | winner | price_quote | live_score | inventor | news_update | ...
    answer_type: str = "unknown"         # person | place | date | number | team | description | unknown
    # ── New routing axes (see architecture note) ──────────────────────────
    # verifiability drives the pipeline path and the output badge.
    # It is the primary routing key — maps directly to DecisionState without
    # any intermediate operator → state translation table.
    #   ground_truth  — stable fact, won't change (capital, inventor)
    #   current_state — verifiable now but dynamic (CEO, stock price, live score)
    #   historical    — past event, can be checked (match result, birth date)
    #   analytical    — verified inputs + inference required (why/how questions)
    #   speculative   — no ground truth exists yet (forecasts, future predictions)
    verifiability: str = "ground_truth"  # ground_truth | current_state | historical | analytical | speculative
    # answer_modality determines output shape, not routing.
    #   value         — single fact (name, number, place)
    #   probability   — likelihood estimate ("will it rise", "is it likely")
    #   explanation   — causal/reasoning ("why did X", "how does Y work")
    #   recommendation — advisory ("should I buy", "best option")
    answer_modality: str = "value"       # value | probability | explanation | recommendation
    # target_variable is what entity/value the user actually wants.
    # Used for tool/agent selection, not routing.
    #   ceo | cfo | founder | capital | match_winner | live_score |
    #   stock_price | news | weather | definition | birth_info | unknown
    target_variable: str = "unknown"
    # time_scope is the temporal frame of the answer.
    time_scope: str = "present"          # past | present | future
    # time_horizon is the lookahead window when time_scope=future.
    time_horizon: str = "unknown"        # 1d | 1w | 1m | 1y | unknown
    # Entity linker output used by structured tools/routing.
    # Examples:
    #   {"subject": "Apple", "ticker": "AAPL"}
    #   {"subject": "Red Sox"}
    linked_entities: Dict[str, str] = field(default_factory=dict)

    # ── QueryProfile v2 (strategy router inputs) ──────────────────────────
    # domain  — broader category mapped from fact_type; drives source selection
    #   finance | sports | news | tech | coding | science | politics | health | general
    domain: str = "general"
    # risk_level — how much verification effort this query warrants
    #   low    : coding, creative, general knowledge
    #   medium : news, political, market data
    #   high   : financial decisions, health advice, job legitimacy, legal
    risk_level: str = "low"
    # user_goal — what the user actually wants to do with the answer
    #   learn   : general knowledge ("what is X", "how does Y work")
    #   decide  : action-oriented ("should I", "is X worth it", "is this legit")
    #   compare : evaluation ("X vs Y", "difference between", "better than")
    #   create  : generation ("write", "compose", "generate")
    #   debug   : fix-oriented ("error", "not working", "fix my")
    user_goal: str = "learn"


# ---------------------------------------------------------------------------
# Verification routing
# ---------------------------------------------------------------------------

class VerificationMode(str, Enum):
    SKIP           = "skip"
    SPECULATIVE    = "speculative"   # parallel with answer
    VERIFY_FIRST   = "verify_first"  # block answer until verified


class AnswerState(str, Enum):
    DRAFT        = "draft"
    CHECKING     = "checking"
    VERIFIED     = "verified"
    CORRECTED    = "corrected"
    CONFLICTING  = "conflicting"
    UNVERIFIED   = "unverified"


class ResponseMode(str, Enum):
    FACTUAL      = "factual"
    REASONED     = "reasoned"
    SPECULATIVE  = "speculative"
    GENERATED    = "generated"
    COMMUNITY    = "community"


class FreshnessClass(str, Enum):
    FRESH       = "fresh"
    SOFT_STALE  = "soft_stale"
    HARD_STALE  = "hard_stale"


# ---------------------------------------------------------------------------
# Draft Model
# ---------------------------------------------------------------------------

@dataclass
class DraftAnswer:
    """Output of the Draft Model Layer."""
    text: str
    token_probs: List[float]
    sequence_confidence: float   # geometric mean of token_probs
    entropy_score: float         # average token entropy
    consensus_score: float = 1.0


# ---------------------------------------------------------------------------
# Agents / Evidence
# ---------------------------------------------------------------------------

@dataclass
class Evidence:
    """A single piece of evidence returned by any agent."""
    evidence_text: str
    source: str
    confidence: float            # 0-1 agent-reported confidence
    timestamp: float             # unix epoch
    raw_text: str = ""           # Preserve the fuller source extract so downstream layers can extract claims from more than one sentence.
    agent_id: str = "unknown"
    is_adversarial: bool = False  # True when this evidence came from a bear-case / contradiction query


@dataclass
class Claim:
    """A structured claim extracted from evidence."""
    subject: str
    relation: str
    value: str
    confidence: float = 1.0


@dataclass
class EvidenceHighlight:
    """Minimal user-facing evidence snippet used to justify a decision."""
    source: str
    snippet: str
    agent_id: str = ""
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# Decision Layer
# ---------------------------------------------------------------------------

class DecisionState(str, Enum):
    VERIFIED           = "VERIFIED"
    UPDATED            = "UPDATED"
    CONFLICTING        = "CONFLICTING"
    LOW_CONFIDENCE     = "LOW_CONFIDENCE"
    UNABLE_TO_VERIFY   = "UNABLE_TO_VERIFY"
    UNVERIFIED         = "UNVERIFIED"
    # Stale draft: verification failed on a current_state query AND the draft
    # appears to reference an older answer (e.g., the previous PM/CEO).
    # Shown to user as "⚠ Stale — unverified" rather than "? Unable to verify"
    # so they know the draft is probably outdated, not just unconfirmable.
    STALE_UNVERIFIED   = "STALE_UNVERIFIED"
    # Community verification states
    COMMUNITY_PENDING  = "COMMUNITY_PENDING"
    COMMUNITY_VERIFIED = "COMMUNITY_VERIFIED"
    # Specialised path states
    GUIDELINE_ALIGNED  = "GUIDELINE_ALIGNED"   # personal advice matched guidelines
    REASONING_SHOWN    = "REASONING_SHOWN"     # analytical — verified inputs gathered, reasoning shown
    SPECULATIVE        = "SPECULATIVE"         # future/forecast — no ground truth, model reasoning only
    GENERATED          = "GENERATED"           # creative — no verification, rated only


@dataclass
class DecisionResult:
    """Output of the Decision Layer."""
    state: DecisionState
    final_answer: str
    original_draft: str
    trust_score: float           # 0-1
    ttl_recommendation: int      # seconds
    commit_type: str             # full | provisional | none
    corrected_spans: List[str] = field(default_factory=list)
    evidence_used: List[Evidence] = field(default_factory=list)
    evidence_highlights: List[EvidenceHighlight] = field(default_factory=list)
    conflict_highlights: List[EvidenceHighlight] = field(default_factory=list)
    ignored_sources: List[str] = field(default_factory=list)
    conflict_reason: Optional[str] = None
    warning_note: Optional[str] = None
    reasoning: Optional[str] = None
    recommendation: Optional[str] = None
    answer_state: Optional[AnswerState] = None
    response_mode: Optional[ResponseMode] = None
    state_detail: Optional[str] = None

    def __post_init__(self) -> None:
        if self.answer_state is None:
            self.answer_state = self._default_answer_state(self.state)
        if self.response_mode is None:
            self.response_mode = self._default_response_mode(self.state)
        if self.state_detail is None:
            self.state_detail = self.state.value

    @staticmethod
    def _default_answer_state(state: DecisionState) -> AnswerState:
        if state == DecisionState.VERIFIED:
            return AnswerState.VERIFIED
        if state == DecisionState.UPDATED:
            return AnswerState.CORRECTED
        if state == DecisionState.CONFLICTING:
            return AnswerState.CONFLICTING
        if state in {
            DecisionState.SPECULATIVE,
            DecisionState.GENERATED,
            DecisionState.COMMUNITY_PENDING,
            DecisionState.COMMUNITY_VERIFIED,
            DecisionState.UNVERIFIED,
            DecisionState.UNABLE_TO_VERIFY,
            DecisionState.STALE_UNVERIFIED,
            DecisionState.LOW_CONFIDENCE,
        }:
            return AnswerState.UNVERIFIED
        return AnswerState.VERIFIED

    @staticmethod
    def _default_response_mode(state: DecisionState) -> ResponseMode:
        if state == DecisionState.REASONING_SHOWN:
            return ResponseMode.REASONED
        if state == DecisionState.SPECULATIVE:
            return ResponseMode.SPECULATIVE
        if state == DecisionState.GENERATED:
            return ResponseMode.GENERATED
        if state in {DecisionState.COMMUNITY_PENDING, DecisionState.COMMUNITY_VERIFIED}:
            return ResponseMode.COMMUNITY
        return ResponseMode.FACTUAL


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

@dataclass
class CacheEntry:
    """A single entry in the verified cache."""
    query: str
    canonical_query: str
    embedding: List[float]
    verified_answer: str
    source: str
    trust_score: float
    ttl: int                     # seconds from creation
    created_at: float            # unix epoch
    fact_type: str
    relation_type: str = "unknown"
    target_variable: str = "unknown"
    correction_flag: bool = False
    provisional: bool = False
    cache_key: str = ""

    @property
    def expires_at(self) -> float:
        return self.created_at + self.ttl

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at

    @property
    def age_seconds(self) -> float:
        return time.time() - self.created_at

    @property
    def effective_cache_key(self) -> str:
        return (self.cache_key or self.canonical_query).strip().lower()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

class UIState(str, Enum):
    CHECKING           = "checking"
    VERIFIED           = "verified"
    UPDATED            = "updated"
    CONFLICTING        = "conflicting"
    LOW_CONFIDENCE     = "low_confidence"
    UNVERIFIED         = "unverified"
    UNABLE             = "unable_to_verify"
    STALE_UNVERIFIED   = "stale_unverified"
    COMMUNITY_PENDING  = "community_pending"
    COMMUNITY_VERIFIED = "community_verified"
    GUIDELINE_ALIGNED  = "guideline_aligned"
    REASONING_SHOWN    = "reasoning_shown"
    SPECULATIVE        = "speculative"
    GENERATED          = "generated"


# ---------------------------------------------------------------------------
# Query Router
# ---------------------------------------------------------------------------

class QueryPath(str, Enum):
    """Which processing path the query router sends a query down."""
    VOLTA       = "volta"         # full verification pipeline
    CODING      = "coding"        # community verification path
    PERSONAL    = "personal"      # clarification + guideline alignment
    CREATIVE    = "creative"      # generation only, community rating
    CONVERSATIONAL = "conversational"  # direct LLM, no agents


# ---------------------------------------------------------------------------
# Community Verification
# ---------------------------------------------------------------------------

@dataclass
class CommunityVote:
    """A single user vote on a coding/advice answer."""
    query_hash: str
    answer_hash: str
    worked: bool               # True = worked, False = did not work
    user_note: str = ""
    timestamp: float = field(default_factory=time.time)
    user_id: str = ""          # who voted — used for rate limiting (one vote per user per answer)


@dataclass
class CommunityRecord:
    """Aggregated community votes for one answer."""
    query_hash: str
    answer_hash: str
    answer_text: str
    worked_count: int = 0
    failed_count: int = 0
    state: str = "COMMUNITY_PENDING"
    last_updated: float = field(default_factory=time.time)

    @property
    def total_votes(self) -> int:
        return self.worked_count + self.failed_count

    @property
    def worked_ratio(self) -> float:
        if self.total_votes == 0:
            return 0.0
        return self.worked_count / self.total_votes


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------

@dataclass
class FeedbackRecord:
    """Immutable log entry — users CANNOT overwrite truth via this."""
    query: str
    draft_answer: str
    verified_answer: str
    was_corrected: bool
    decision_state: str
    canonical_query: str = ""
    user_id: str = ""
    source: str = ""
    agent_id: str = ""
    user_feedback: str = ""
    feedback_note: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class DriftRecord:
    """Captures when a previously verified answer changes for the same canonical query."""
    query: str
    canonical_query: str
    old_answer: str
    new_answer: str
    old_source: str
    new_source: str
    fact_type: str
    timestamp: float = field(default_factory=time.time)
