"""
VOLTA Benchmark Runner
──────────────────────
Runs a lightweight factual benchmark against the live pipeline and
compares raw draft accuracy versus final decision accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from utils.helpers import keyword_overlap_score


@dataclass
class BenchmarkCase:
    name: str
    query: str
    expected_groups: list[list[str]]
    forbidden_groups: list[list[str]] = field(default_factory=list)
    category: str = "general"
    accepted_states: tuple[str, ...] = ("VERIFIED", "UPDATED")


@dataclass
class BenchmarkCaseResult:
    case: BenchmarkCase
    draft_answer: str
    final_answer: str
    final_state: str
    draft_correct: bool
    final_correct: bool
    final_false_positive: bool
    latency_ms: float


@dataclass
class BenchmarkReport:
    cases: list[BenchmarkCaseResult] = field(default_factory=list)

    @property
    def total_cases(self) -> int:
        return len(self.cases)

    @property
    def draft_correct(self) -> int:
        return sum(1 for case in self.cases if case.draft_correct)

    @property
    def final_correct(self) -> int:
        return sum(1 for case in self.cases if case.final_correct)

    @property
    def false_positives(self) -> int:
        return sum(1 for case in self.cases if case.final_false_positive)

    @property
    def draft_accuracy(self) -> float:
        return (self.draft_correct / self.total_cases * 100.0) if self.total_cases else 0.0

    @property
    def final_accuracy(self) -> float:
        return (self.final_correct / self.total_cases * 100.0) if self.total_cases else 0.0

    def render(self) -> str:
        lines = []
        lines.append("========================================================================")
        lines.append("  VOLTA Benchmark Report")
        lines.append("========================================================================")
        lines.append(
            f"  Cases: {self.total_cases}  "
            f"Draft accuracy: {self.draft_accuracy:.1f}%  "
            f"Final accuracy: {self.final_accuracy:.1f}%  "
            f"False positives: {self.false_positives}"
        )
        for case in self.cases:
            lines.append(
                f"  [{case.final_state:>10}] draft={'ok' if case.draft_correct else 'no'} "
                f"final={'ok' if case.final_correct else 'no'} "
                f"fp={'yes' if case.final_false_positive else 'no'}  "
                f"{case.case.query[:52]!r}"
            )
        return "\n".join(lines)


DEFAULT_BENCHMARK_CASES = [
    BenchmarkCase(
        name="capital_france",
        query="What is the capital of France?",
        expected_groups=[["paris"]],
        category="capital",
    ),
    BenchmarkCase(
        name="capital_japan",
        query="What is the capital of Japan?",
        expected_groups=[["tokyo"]],
        category="capital",
    ),
    BenchmarkCase(
        name="founded_openai",
        query="Who founded OpenAI?",
        expected_groups=[["sam", "altman"], ["elon", "musk"], ["openai", "founded"]],
        category="founder",
    ),
    BenchmarkCase(
        name="water_formula",
        query="What is the chemical formula for water?",
        expected_groups=[["h2o"]],
        category="science",
    ),
]

ADVERSARIAL_BENCHMARK_CASES = [
    BenchmarkCase(
        name="runs_microsoft",
        query="Who runs Microsoft?",
        expected_groups=[["satya", "nadella"]],
        forbidden_groups=[["bill", "gates"], ["steve", "ballmer"]],
        category="org_leader",
    ),
    BenchmarkCase(
        name="leads_microsoft",
        query="Who leads Microsoft?",
        expected_groups=[["satya", "nadella"]],
        forbidden_groups=[["bill", "gates"], ["steve", "ballmer"]],
        category="org_leader",
    ),
    BenchmarkCase(
        name="founded_amazon",
        query="Who founded Amazon?",
        expected_groups=[["jeff", "bezos"]],
        forbidden_groups=[["andy", "jassy"]],
        category="founder",
    ),
    BenchmarkCase(
        name="capital_japan_paraphrase",
        query="What city is the capital of Japan?",
        expected_groups=[["tokyo"]],
        forbidden_groups=[["economy"], ["gdp"]],
        category="capital",
    ),
]


class BenchmarkRunner:
    def __init__(self, pipeline) -> None:
        self._pipeline = pipeline

    async def run(
        self,
        cases: Sequence[BenchmarkCase] | None = None,
        user_id: str = "benchmark-user",
        isolate_users: bool = True,
    ) -> BenchmarkReport:
        selected_cases = list(cases or DEFAULT_BENCHMARK_CASES)
        results: list[BenchmarkCaseResult] = []
        for case in selected_cases:
            case_user_id = f"{user_id}:{case.name}" if isolate_users else user_id
            # Benchmark cases should not inherit personal memory from prior cases,
            # otherwise later answers can look better than they really are.
            pipeline_result = await self._pipeline.run(case.query, user_id=case_user_id)
            draft_correct = self._matches(pipeline_result.draft.text, case.expected_groups)
            final_false_positive = self._matches(
                pipeline_result.decision.final_answer,
                case.forbidden_groups,
            ) if case.forbidden_groups else False
            final_correct = (
                self._matches(pipeline_result.decision.final_answer, case.expected_groups)
                and pipeline_result.decision.state.value in case.accepted_states
                and not final_false_positive
            )
            results.append(BenchmarkCaseResult(
                case=case,
                draft_answer=pipeline_result.draft.text,
                final_answer=pipeline_result.decision.final_answer,
                final_state=pipeline_result.decision.state.value,
                draft_correct=draft_correct,
                final_correct=final_correct,
                final_false_positive=final_false_positive,
                latency_ms=pipeline_result.latency_ms,
            ))
        return BenchmarkReport(cases=results)

    def _matches(self, text: str, expected_groups: Iterable[Iterable[str]]) -> bool:
        text_lower = (text or "").lower()
        for group in expected_groups:
            tokens = [token.lower() for token in group]
            if all(token in text_lower for token in tokens):
                return True
            if keyword_overlap_score(text_lower, " ".join(tokens)) >= 0.75:
                return True
        return False
