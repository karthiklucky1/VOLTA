"""
Truth Engine
────────────
Standalone trust-aware evidence verifier for structured inputs.

This module is intentionally deterministic: it profiles the query, validates
incoming evidence, clusters supporting values, scores agreement/recency/
consistency/diversity, and returns a structured JSON-ready verdict.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import re
from typing import Any, Dict, List, Optional

from query.understanding import QueryUnderstandingLayer
from utils.embeddings import semantic_similarity
from utils.logging import get_logger
from utils.models import QueryResult

logger = get_logger("verification.truth_engine")


_JOB_SIGNALS = {
    "job", "jobs", "career", "careers", "resume", "interview",
    "hiring", "offer", "recruiter", "recruitment",
}
_CURRENCY_QUERY_SIGNALS = {
    "stock price", "share price", "price quote", "market price",
}
_TRIM_RE = re.compile(r"\s+")
_NUMERIC_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


@dataclass
class VerificationProfile:
    intent_type: str
    domain: str
    time_sensitivity: str
    risk_level: str
    uncertainty_type: str
    strategy: str
    query_result: QueryResult


@dataclass
class ValidatedEvidence:
    source: str
    value: Any
    text_value: str
    numeric_value: Optional[float]
    timestamp: Optional[float]
    source_trust: float
    recency_score: float

    @property
    def weight(self) -> float:
        return self.source_trust * max(self.recency_score, 0.35)


@dataclass
class EvidenceCluster:
    items: List[ValidatedEvidence]
    is_numeric: bool

    @property
    def sources(self) -> List[str]:
        seen: set[str] = set()
        ordered: List[str] = []
        for item in self.items:
            if item.source not in seen:
                seen.add(item.source)
                ordered.append(item.source)
        return ordered

    @property
    def total_weight(self) -> float:
        return sum(item.weight for item in self.items)

    @property
    def avg_source_trust(self) -> float:
        if not self.items:
            return 0.0
        return sum(item.source_trust for item in self.items) / len(self.items)

    @property
    def avg_recency(self) -> float:
        if not self.items:
            return 0.0
        return sum(item.recency_score for item in self.items) / len(self.items)

    @property
    def representative(self) -> ValidatedEvidence:
        return max(self.items, key=lambda item: (item.weight, item.source_trust))

    @property
    def centroid(self) -> float:
        if not self.items:
            return 0.0
        if not self.is_numeric:
            return 0.0
        weighted = sum((item.numeric_value or 0.0) * item.weight for item in self.items)
        denom = sum(item.weight for item in self.items) or 1.0
        return weighted / denom

    def consistency_score(self, threshold: float) -> float:
        if not self.items:
            return 0.0
        if len(self.items) == 1:
            return 0.60
        if self.is_numeric:
            center = self.centroid
            deviations = [
                abs((item.numeric_value or 0.0) - center) / max(abs(center), 1.0)
                for item in self.items
            ]
            avg_dev = sum(deviations) / len(deviations)
            return max(0.0, min(1.0, 1.0 - (avg_dev / max(threshold, 1e-6))))
        rep = self.representative.text_value
        sims = [semantic_similarity(rep, item.text_value) for item in self.items]
        return max(0.0, min(1.0, sum(sims) / len(sims)))


class TruthEngine:
    """
    Deterministic evidence verifier for structured evidence arrays.
    """

    def __init__(self) -> None:
        self._query_layer = QueryUnderstandingLayer()

    def verify(self, query: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
        profile = self._profile_query(query)
        if profile.strategy == "llm_only":
            return self._finalise(
                answer="Creative queries are not verifiable against structured evidence alone.",
                confidence=0.20,
                state="LOW_CONFIDENCE",
                sources_used=[],
                ignored_sources=[],
                reasoning="Query profile is creative, so strict evidence verification is not applicable.",
                recommendation="Use VOLTA's creative path instead of the truth engine for this query.",
            )

        valid_items, ignored_sources = self._validate_evidence(profile, evidence)
        if not valid_items:
            return self._finalise(
                answer="No structurally valid evidence was provided.",
                confidence=0.20,
                state="LOW_CONFIDENCE",
                sources_used=[],
                ignored_sources=ignored_sources,
                reasoning="All evidence items were missing required fields, had invalid trust scores, or failed basic structural validation.",
                recommendation="Provide at least two trustworthy evidence items with valid values and timestamps.",
            )

        numeric_items = [item for item in valid_items if item.numeric_value is not None]
        query_expects_numeric = self._query_expects_numeric(profile.query_result)
        use_numeric = bool(numeric_items) if query_expects_numeric else (
            len(numeric_items) >= max(2, math.ceil(len(valid_items) / 2))
        )
        threshold = self._deviation_threshold(profile)
        clusters = (
            self._cluster_numeric(numeric_items, threshold)
            if use_numeric else
            self._cluster_text(valid_items)
        )

        if not clusters:
            return self._finalise(
                answer="No usable evidence clusters could be formed.",
                confidence=0.25,
                state="LOW_CONFIDENCE",
                sources_used=[],
                ignored_sources=ignored_sources,
                reasoning="Evidence values were too fragmented or structurally inconsistent to support a stable answer.",
                recommendation="Provide more consistent evidence from higher-trust sources.",
            )

        best_cluster = self._select_best_cluster(clusters)
        non_best = [cluster for cluster in clusters if cluster is not best_cluster]
        meaningful_conflict, contradiction_penalty, conflict_sources = self._contradiction_penalty(
            best_cluster,
            non_best,
        )
        agreement_score = len(best_cluster.items) / max(len(valid_items), 1)
        avg_source_trust = best_cluster.avg_source_trust
        recency_score = best_cluster.avg_recency
        consistency_score = best_cluster.consistency_score(threshold)
        diversity_score = min(1.0, len(best_cluster.sources) / 2.0)
        trust_score = (
            (0.30 * avg_source_trust)
            + (0.25 * agreement_score)
            + (0.15 * recency_score)
            + (0.15 * consistency_score)
            + (0.15 * diversity_score)
            - contradiction_penalty
        )
        trust_score = max(0.0, min(1.0, trust_score))

        ignored_sources.extend(
            source
            for source in conflict_sources
            if source not in ignored_sources
        )

        profile.uncertainty_type = self._uncertainty_type(
            meaningful_conflict=meaningful_conflict,
            agreement_score=agreement_score,
            valid_items=valid_items,
        )
        state = self._decide_state(
            trust_score=trust_score,
            agreement_score=agreement_score,
            meaningful_conflict=meaningful_conflict,
        )
        answer = self._build_answer(profile.query_result, best_cluster)
        reasoning = self._build_reasoning(
            profile=profile,
            best_cluster=best_cluster,
            agreement_score=agreement_score,
            consistency_score=consistency_score,
            meaningful_conflict=meaningful_conflict,
            ignored_sources=ignored_sources,
            threshold=threshold,
        )
        recommendation = self._recommendation(state, profile.strategy)

        return self._finalise(
            answer=answer,
            confidence=trust_score,
            state=state,
            sources_used=best_cluster.sources,
            ignored_sources=ignored_sources,
            reasoning=reasoning,
            recommendation=recommendation,
        )

    def _profile_query(self, query: str) -> VerificationProfile:
        qr = self._query_layer.process(query)
        query_lower = query.lower()

        if qr.intent == "creative" or qr.query_class == "creative":
            intent_type = "creative"
        elif qr.user_goal in {"decide", "compare"} or qr.answer_modality == "recommendation":
            intent_type = "decision"
        elif qr.answer_modality == "explanation" or qr.query_class == "reasoning":
            intent_type = "exploratory"
        else:
            intent_type = "factual"

        if qr.domain == "finance":
            domain = "finance"
        elif qr.domain == "news":
            domain = "news"
        elif any(sig in query_lower for sig in _JOB_SIGNALS):
            domain = "jobs"
        else:
            domain = "general"

        if qr.verifiability == "current_state" or qr.fact_type in {"market", "sports_live"}:
            time_sensitivity = "real-time"
        elif qr.time_sensitive == "current" or qr.fact_type == "news_live" or qr.verifiability == "historical":
            time_sensitivity = "recent"
        else:
            time_sensitivity = "static"

        risk_level = qr.risk_level if qr.risk_level in {"low", "medium", "high"} else "low"

        if intent_type == "creative":
            strategy = "llm_only"
        elif time_sensitivity == "real-time" or risk_level == "high":
            strategy = "strict_verify"
        elif intent_type == "decision":
            strategy = "multi_source_reasoning"
        elif intent_type == "exploratory":
            strategy = "aggregation_mode"
        else:
            strategy = "default_verification"

        return VerificationProfile(
            intent_type=intent_type,
            domain=domain,
            time_sensitivity=time_sensitivity,
            risk_level=risk_level,
            uncertainty_type="unknown",
            strategy=strategy,
            query_result=qr,
        )

    def _validate_evidence(
        self,
        profile: VerificationProfile,
        evidence: List[Dict[str, Any]],
    ) -> tuple[List[ValidatedEvidence], List[str]]:
        valid: List[ValidatedEvidence] = []
        ignored: List[str] = []
        for item in evidence:
            source = str(item.get("source", "")).strip()
            if not source:
                continue

            trust_raw = item.get("source_trust")
            try:
                source_trust = float(trust_raw)
            except (TypeError, ValueError):
                ignored.append(source)
                continue
            if not 0.0 <= source_trust <= 1.0:
                ignored.append(source)
                continue

            value = item.get("value")
            if value is None:
                ignored.append(source)
                continue

            text_value = str(value).strip()
            if not text_value:
                ignored.append(source)
                continue

            numeric_value = self._coerce_numeric(value, profile.query_result)
            if self._invalid_range(profile.query_result, numeric_value):
                ignored.append(source)
                continue

            timestamp = self._parse_timestamp(item.get("timestamp"))
            recency = self._recency_score(timestamp, profile.time_sensitivity)
            valid.append(
                ValidatedEvidence(
                    source=source,
                    value=value,
                    text_value=text_value,
                    numeric_value=numeric_value,
                    timestamp=timestamp,
                    source_trust=source_trust,
                    recency_score=recency,
                )
            )
        return valid, ignored

    def _query_expects_numeric(self, qr: QueryResult) -> bool:
        return (
            qr.answer_type == "number"
            or qr.target_variable in {"stock_price"}
            or qr.relation_type in {
                "price_quote",
                "sci_formula",
                "sci_boiling_point",
                "sci_melting_point",
                "sci_atomic_property",
                "sci_physical_constant",
                "demographic_population",
            }
        )

    def _coerce_numeric(self, value: Any, qr: QueryResult) -> Optional[float]:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            if not math.isfinite(float(value)):
                return None
            return float(value)
        if not self._query_expects_numeric(qr):
            return None
        if isinstance(value, str):
            match = _NUMERIC_RE.search(value.replace("$", ""))
            if not match:
                return None
            try:
                number = float(match.group(0).replace(",", ""))
            except ValueError:
                return None
            return number if math.isfinite(number) else None
        return None

    def _invalid_range(self, qr: QueryResult, numeric_value: Optional[float]) -> bool:
        if numeric_value is None:
            return False
        if qr.target_variable == "stock_price":
            return numeric_value <= 0.0
        if qr.relation_type == "demographic_population":
            return numeric_value <= 0.0
        return abs(numeric_value) > 1e15

    def _parse_timestamp(self, value: Any) -> Optional[float]:
        if value is None or value == "":
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if not isinstance(value, str):
            return None
        text = value.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()

    def _recency_score(self, timestamp: Optional[float], time_sensitivity: str) -> float:
        if timestamp is None:
            return 0.75
        age_seconds = max(0.0, datetime.now(tz=timezone.utc).timestamp() - timestamp)
        if time_sensitivity == "real-time":
            if age_seconds <= 15 * 60:
                return 1.0
            if age_seconds <= 60 * 60:
                return 0.90
            if age_seconds <= 6 * 60 * 60:
                return 0.70
            return 0.35
        if time_sensitivity == "recent":
            if age_seconds <= 24 * 60 * 60:
                return 1.0
            if age_seconds <= 3 * 24 * 60 * 60:
                return 0.85
            if age_seconds <= 7 * 24 * 60 * 60:
                return 0.65
            return 0.40
        if age_seconds <= 30 * 24 * 60 * 60:
            return 1.0
        if age_seconds <= 365 * 24 * 60 * 60:
            return 0.85
        return 0.70

    def _deviation_threshold(self, profile: VerificationProfile) -> float:
        if profile.domain == "finance" or profile.time_sensitivity == "real-time":
            return 0.03
        return 0.05

    def _cluster_numeric(
        self,
        items: List[ValidatedEvidence],
        threshold: float,
    ) -> List[EvidenceCluster]:
        clusters: List[EvidenceCluster] = []
        for item in sorted(items, key=lambda entry: entry.numeric_value or 0.0):
            placed = False
            for cluster in clusters:
                center = cluster.centroid or (item.numeric_value or 0.0)
                if center == 0:
                    relative = abs((item.numeric_value or 0.0) - center)
                else:
                    relative = abs((item.numeric_value or 0.0) - center) / abs(center)
                if relative <= threshold:
                    cluster.items.append(item)
                    placed = True
                    break
            if not placed:
                clusters.append(EvidenceCluster(items=[item], is_numeric=True))
        return clusters

    def _cluster_text(self, items: List[ValidatedEvidence]) -> List[EvidenceCluster]:
        clusters: List[EvidenceCluster] = []
        for item in items:
            norm = self._normalise_text(item.text_value)
            placed = False
            for cluster in clusters:
                rep = cluster.representative.text_value
                same = norm == self._normalise_text(rep)
                similar = semantic_similarity(norm, self._normalise_text(rep)) >= 0.86
                if same or similar:
                    cluster.items.append(item)
                    placed = True
                    break
            if not placed:
                clusters.append(EvidenceCluster(items=[item], is_numeric=False))
        return clusters

    def _select_best_cluster(self, clusters: List[EvidenceCluster]) -> EvidenceCluster:
        return max(
            clusters,
            key=lambda cluster: (
                cluster.total_weight,
                len(cluster.items),
                cluster.avg_source_trust,
                cluster.avg_recency,
            ),
        )

    def _contradiction_penalty(
        self,
        best_cluster: EvidenceCluster,
        others: List[EvidenceCluster],
    ) -> tuple[bool, float, List[str]]:
        if not others:
            return False, 0.0, []
        second = max(others, key=lambda cluster: (cluster.total_weight, len(cluster.items)))
        total_weight = best_cluster.total_weight + sum(cluster.total_weight for cluster in others)
        second_share = second.total_weight / max(total_weight, 1e-6)
        meaningful = second_share >= 0.25 or len(second.items) >= 2
        if not meaningful:
            ignored = []
            for cluster in others:
                ignored.extend(cluster.sources)
            return False, 0.0, ignored
        penalty = min(0.30, 0.12 + (0.25 * second_share))
        ignored = []
        for cluster in others:
            ignored.extend(cluster.sources)
        return True, penalty, ignored

    def _uncertainty_type(
        self,
        *,
        meaningful_conflict: bool,
        agreement_score: float,
        valid_items: List[ValidatedEvidence],
    ) -> str:
        if not valid_items:
            return "unknown"
        if meaningful_conflict:
            return "conflict"
        if agreement_score < 0.50:
            return "ambiguous"
        return "stable"

    def _decide_state(
        self,
        *,
        trust_score: float,
        agreement_score: float,
        meaningful_conflict: bool,
    ) -> str:
        if meaningful_conflict:
            return "CONFLICTING"
        if trust_score >= 0.78 and agreement_score >= 0.50:
            return "VERIFIED"
        return "LOW_CONFIDENCE"

    def _build_answer(self, qr: QueryResult, cluster: EvidenceCluster) -> str:
        if cluster.is_numeric:
            value = cluster.centroid
            if qr.target_variable == "stock_price" or any(sig in qr.raw_query.lower() for sig in _CURRENCY_QUERY_SIGNALS):
                subject = qr.linked_entities.get("subject") or (qr.entities[0] if qr.entities else "The asset")
                return f"{subject} stock price is approximately ${value:.2f}"
            if qr.relation_type == "demographic_population":
                subject = qr.linked_entities.get("subject") or (qr.entities[0] if qr.entities else "The population")
                return f"{subject} population is approximately {value:,.0f}"
            if qr.relation_type.startswith("sci_"):
                return f"Best-supported value is approximately {self._format_numeric(value)}"
            return f"Best-supported value is approximately {self._format_numeric(value)}"
        return cluster.representative.text_value

    def _build_reasoning(
        self,
        *,
        profile: VerificationProfile,
        best_cluster: EvidenceCluster,
        agreement_score: float,
        consistency_score: float,
        meaningful_conflict: bool,
        ignored_sources: List[str],
        threshold: float,
    ) -> str:
        used_count = len(best_cluster.sources)
        if best_cluster.is_numeric:
            if len(best_cluster.items) > 1:
                spread = [
                    abs((item.numeric_value or 0.0) - best_cluster.centroid) / max(abs(best_cluster.centroid), 1.0)
                    for item in best_cluster.items
                ]
                within = max(spread) * 100 if spread else 0.0
                core = (
                    f"{used_count} trusted source{'s' if used_count != 1 else ''} agree within "
                    f"{within:.1f}% range"
                )
            else:
                core = "Only one usable numeric source survived structural validation"
        else:
            core = (
                f"{used_count} trusted source{'s' if used_count != 1 else ''} support the same answer cluster"
            )

        if meaningful_conflict:
            core += "; separate evidence clusters remain in conflict"
        elif ignored_sources:
            core += f"; ignored {len(ignored_sources)} outlier or weak source{'s' if len(ignored_sources) != 1 else ''}"

        if profile.strategy == "strict_verify" and consistency_score < 0.75:
            core += "; strict verification mode lowered confidence due to weaker internal consistency"
        elif profile.strategy == "multi_source_reasoning":
            core += "; multi-source reasoning favored the highest-trust agreeing cluster"

        return core

    def _recommendation(self, state: str, strategy: str) -> str:
        if state == "VERIFIED":
            return "Safe to rely on this information"
        if state == "CONFLICTING":
            return "Check an official or fresher source before relying on this information"
        if strategy == "strict_verify":
            return "Do not rely on this yet; gather fresher or more authoritative sources"
        return "Treat this as tentative and verify with additional trustworthy sources"

    def _normalise_text(self, text: str) -> str:
        trimmed = re.sub(r"[^\w\s.$%-]+", " ", text.lower())
        return _TRIM_RE.sub(" ", trimmed).strip()

    def _format_numeric(self, value: float) -> str:
        if abs(value) >= 1000 and float(value).is_integer():
            return f"{value:,.0f}"
        if float(value).is_integer():
            return f"{value:.0f}"
        return f"{value:.2f}"

    def _finalise(
        self,
        *,
        answer: str,
        confidence: float,
        state: str,
        sources_used: List[str],
        ignored_sources: List[str],
        reasoning: str,
        recommendation: str,
    ) -> Dict[str, Any]:
        dedup_ignored: List[str] = []
        seen: set[str] = set()
        for source in ignored_sources:
            if source in sources_used or source in seen:
                continue
            seen.add(source)
            dedup_ignored.append(source)
        return {
            "answer": answer,
            "confidence": round(max(0.0, min(1.0, confidence)), 2),
            "state": state,
            "sources_used": sources_used,
            "ignored_sources": dedup_ignored,
            "reasoning": reasoning,
            "recommendation": recommendation,
        }
