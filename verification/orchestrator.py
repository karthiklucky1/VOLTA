"""
Verification Orchestrator
──────────────────────────
The core control unit for all verification work.  It:

  1. Receives the query + draft answer
  2. Rewrites the query for evidence retrieval
  3. Selects the agent execution path based on fact_type + intent
  4. Executes agents (async, with timeout)
  5. Returns collected evidence to the Evidence Processing Layer

Agent path rules
  ─────────────────────────────────────────────────────────────
  fact_type == 'opinion'                → A → B → C
  fact_type in ('market','political')   → A → B
  else (factual, scientific, etc.)      → A only
  ─────────────────────────────────────────────────────────────

Agent C (social) NEVER overrides factual answers — that constraint is
enforced in the Decision Layer, not here.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import List

from config import CONFIG
from utils.models import DraftAnswer, Evidence, QueryResult, VerificationMode
from utils.logging import get_logger
from utils.metrics import OBSERVABILITY
from alerts.telegram import ALERT_MANAGER
from verification.policy import POLICY_ENGINE

logger = get_logger("verification.orchestrator")


@dataclass
class VerificationRunResult:
    evidence: List[Evidence] = field(default_factory=list)
    degraded: bool = False
    degraded_reason: str = ""
    attempted_agents: List[str] = field(default_factory=list)
    skipped_agents: List[str] = field(default_factory=list)


class VerificationOrchestrator:
    """
    Wires together the agent system and drives evidence collection.
    Agents are injected at construction time to keep this layer testable.
    """

    def __init__(self, agent_a, agent_b, agent_c) -> None:
        self._agent_a = agent_a
        self._agent_b = agent_b
        self._agent_c = agent_c
        # Simple in-process circuit breaker prevents repeatedly calling a sick dependency.
        self._consecutive_failures: dict[str, int] = {"A": 0, "B": 0, "C": 0}
        self._circuit_open_until: dict[str, float] = {"A": 0.0, "B": 0.0, "C": 0.0}

    async def run(
        self,
        query_result: QueryResult,
        draft: DraftAnswer,
        mode: VerificationMode,
    ) -> VerificationRunResult:
        """
        Orchestrate evidence gathering. Returns evidence plus degradation metadata
        so the pipeline can fail safe without pretending verification was clean.
        """
        if mode == VerificationMode.SKIP:
            logger.info("Orchestrator: mode=SKIP → no evidence gathering")
            return VerificationRunResult()

        t0 = time.monotonic()
        rewritten_query = self._rewrite_for_retrieval(query_result, draft)
        logger.info(f"Orchestrator: rewritten query → {rewritten_query!r}")

        path = self._select_agent_path(query_result)
        logger.info(f"Orchestrator: agent path → {path}")

        evidence: List[Evidence] = []
        degradation_reasons: List[str] = []
        attempted_agents: List[str] = []
        skipped_agents: List[str] = []
        per_agent_t, total_t = self._timeouts_for(query_result)

        async def _run_agents() -> None:
            for agent_id in path:
                if self._circuit_is_open(agent_id):
                    # Circuit breaker skips unhealthy agents to protect latency during incidents.
                    skipped_agents.append(agent_id)
                    OBSERVABILITY.incr("verification.agent.skipped", agent=agent_id)  # Skips reveal when the circuit breaker is active.
                    reason = f"Agent {agent_id} skipped while circuit breaker is open"
                    degradation_reasons.append(reason)
                    logger.warning(f"  {reason}")
                    continue

                attempted_agents.append(agent_id)
                OBSERVABILITY.incr("verification.agent.attempted", agent=agent_id)  # Attempt counts show which agents are hot in production.
                agent = self._get_agent(agent_id)
                try:
                    # Per-agent hard cap — one slow API can't eat the whole budget
                    agent_evidence = await asyncio.wait_for(
                        agent.query(rewritten_query, query_result),
                        timeout=per_agent_t,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        f"  Agent {agent_id} timed out after {per_agent_t}s — skipping"
                    )
                    OBSERVABILITY.incr("verification.agent.timeout", agent=agent_id)  # Timeouts are a primary operational failure mode.
                    self._record_agent_failure(agent_id)
                    ALERT_MANAGER.record_failure(
                        f"agent_{agent_id.lower()}",
                        f"Timed out after {per_agent_t}s",
                    )
                    degradation_reasons.append(
                        f"Agent {agent_id} timed out after {per_agent_t}s"
                    )
                    agent_evidence = []
                except Exception as agent_err:
                    logger.warning(f"  Agent {agent_id} error: {agent_err}")
                    OBSERVABILITY.incr("verification.agent.error", agent=agent_id)  # Error counts let you distinguish hard failures from timeouts.
                    self._record_agent_failure(agent_id)
                    ALERT_MANAGER.record_failure(
                        f"agent_{agent_id.lower()}", str(agent_err)
                    )
                    degradation_reasons.append(f"Agent {agent_id} error: {agent_err}")
                    agent_evidence = []
                else:
                    # Success — reset failure counter for this agent
                    OBSERVABILITY.incr("verification.agent.success", agent=agent_id)  # Success rate is the key denominator for agent reliability.
                    self._record_agent_success(agent_id)
                    ALERT_MANAGER.record_success(f"agent_{agent_id.lower()}")

                evidence.extend(agent_evidence)
                logger.debug(
                    f"  Agent {agent_id} returned {len(agent_evidence)} evidence items"
                )
                # Only static questions can short-circuit on Agent A alone.
                if self._should_short_circuit_after_agent_a(
                    agent_id,
                    query_result,
                    agent_evidence,
                ):
                    logger.debug("  Agent A sufficient → skipping further agents")
                    break

        try:
            # Total ceiling across all agents combined
            await asyncio.wait_for(_run_agents(), timeout=total_t)
        except asyncio.TimeoutError:
            OBSERVABILITY.incr("verification.run.timeout")  # Whole-run timeouts indicate your global verification budget is too small.
            degradation_reasons.append(
                f"Verification timed out after {total_t}s and returned partial evidence"
            )
            logger.warning(
                f"Orchestrator: total timeout after {total_t}s — "
                f"returning partial evidence ({len(evidence)} items)"
            )

        result = VerificationRunResult(
            evidence         = evidence,
            degraded         = bool(degradation_reasons),
            degraded_reason  = "; ".join(degradation_reasons[:3]),
            attempted_agents = attempted_agents,
            skipped_agents   = skipped_agents,
        )
        OBSERVABILITY.observe(  # Verification latency is a first-class SLO for user-facing trust systems.
            "verification.run.latency_ms",
            (time.monotonic() - t0) * 1000,
            mode=mode.value,
        )
        OBSERVABILITY.gauge("verification.run.evidence_count", len(result.evidence), mode=mode.value)
        if result.degraded:
            OBSERVABILITY.incr("verification.run.degraded", mode=mode.value)
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _rewrite_for_retrieval(
        self,
        query_result: QueryResult,
        draft: DraftAnswer,
    ) -> str:
        """
        Produce a retrieval-optimised version of the query by appending
        key entities, which helps keyword-based retrieval engines.
        """
        base = query_result.canonical_query
        if query_result.entities:
            entity_str = " ".join(query_result.entities[:3])  # top-3 entities
            return f"{base} {entity_str}"
        return base

    def _select_agent_path(self, query_result: QueryResult) -> List[str]:
        return POLICY_ENGINE.select_agent_path(query_result)

    def _timeouts_for(self, query_result: QueryResult) -> tuple[float, float]:
        """
        Use query-aware verification budgets instead of a single global cap.
        Current role-holder queries need enough room for Agent B search results,
        and recent sports-result lookups need even more room for the structured
        cricket/results APIs.
        """
        per_agent = CONFIG.verification.per_agent_timeout_seconds
        total = CONFIG.verification.agent_timeout_seconds
        relation = (query_result.relation_type or "").lower()

        if (
            relation == "winner"
            and query_result.verifiability in {"historical", "current_state"}
        ):
            # Sports winner queries always need extra budget regardless of whether
            # they were routed to sports_live (API) or historical (Wikipedia).
            # Previously gated on fact_type=="sports_live" which blocked historical
            # winners (Champions League 1987) that Fix 4 reroutes to "historical".
            return max(per_agent, 8.0), max(total, 8.5)

        if relation in {"org_leader", "org_finance_leader", "head_of_state", "chief_minister"} and query_result.time_sensitive == "current":
            # Political role-holder queries need extra budget: Wikipedia + DDG both
            # required to surface the current incumbent reliably.
            return max(per_agent, 6.0), max(total, 7.0)

        if relation in {"capital", "inventor", "org_founder"}:
            return max(per_agent, 4.0), max(total, 5.0)

        if relation == "economic_indicator":
            # GDP/inflation/unemployment queries hit macroeconomics APIs and
            # Wikipedia country pages — both need more than the 3s default.
            return max(per_agent, 5.0), max(total, 6.0)

        return per_agent, total

    def _get_agent(self, agent_id: str):
        return {"A": self._agent_a, "B": self._agent_b, "C": self._agent_c}[agent_id]

    @staticmethod
    def _evidence_is_sufficient(evidence: List[Evidence]) -> bool:
        """True if at least one high-confidence evidence item was returned."""
        return any(e.confidence >= 0.85 for e in evidence)

    def _should_short_circuit_after_agent_a(
        self,
        agent_id: str,
        query_result: QueryResult,
        evidence: List[Evidence],
    ) -> bool:
        if agent_id != "A" or query_result.intent == "opinion":
            return False
        if not self._evidence_is_sufficient(evidence):
            return False
        if query_result.query_class == "factual_dynamic":
            return False
        if query_result.fact_type in {"market", "sports", "sports_live", "news_live", "political"}:
            return False
        if query_result.time_sensitive == "current":
            return False
        # Scientific property queries need Agent B even when Agent A returns high-confidence
        # evidence — Wikipedia often selects a tangential sentence rather than the specific
        # measurement or formula sentence that the structural validator requires.
        if query_result.fact_type == "scientific":
            return False
        return True

    def _circuit_is_open(self, agent_id: str) -> bool:
        return time.time() < self._circuit_open_until.get(agent_id, 0.0)

    def _record_agent_failure(self, agent_id: str) -> None:
        self._consecutive_failures[agent_id] = self._consecutive_failures.get(agent_id, 0) + 1
        if self._consecutive_failures[agent_id] >= CONFIG.verification.agent_circuit_breaker_threshold:
            # Open the circuit for a short cooldown so repeated failures stop hurting tail latency.
            self._circuit_open_until[agent_id] = (
                time.time() + CONFIG.verification.agent_circuit_breaker_cooldown_seconds
            )

    def _record_agent_success(self, agent_id: str) -> None:
        # A healthy response closes the circuit immediately and resets the failure streak.
        self._consecutive_failures[agent_id] = 0
        self._circuit_open_until[agent_id] = 0.0
