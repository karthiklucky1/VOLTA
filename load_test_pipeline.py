"""
VOLTA In-Process Load Test
──────────────────────────
Runs concurrent traffic directly against VOLTAPipeline without requiring an
HTTP server. This is the fastest way to validate:

  - concurrent-user stability
  - cache consistency
  - Redis-backed rate limiting
  - latency distribution
  - answer/state consistency per repeated query

Usage:
  cd volta && python3 load_test_pipeline.py
  cd volta && python3 load_test_pipeline.py --requests 100 --concurrency 20 --users 25
  cd volta && python3 load_test_pipeline.py --profile factual
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv

load_dotenv()  # Load Redis/API credentials before importing the pipeline.

from pipeline import VOLTAPipeline
from utils.logging import get_logger

log = get_logger("load_test")


_PROFILES: dict[str, list[str]] = {
    "mixed": [
        "What is the capital of France?",
        "What is the capital of Japan?",
        "Who founded OpenAI?",
        "Who is the current CEO of OpenAI?",
        "How do I reverse a string in Python?",
        "Write a haiku about Python programming",
        "What is a good diet plan for weight loss?",
        "Will Apple stock go up next week?",
        "Who won the last Red Sox game?",
        "What is the live score of the Yankees game?",
    ],
    "factual": [
        "What is the capital of France?",
        "What is the capital of Japan?",
        "Who founded OpenAI?",
        "Who founded Amazon?",
        "Who runs Microsoft?",
        "What city is the capital of Japan?",
    ],
    "dynamic": [
        "Who is the current CEO of OpenAI?",
        "What is the current Apple stock price?",
        "Who won the last Red Sox game?",
        "What is the live score of the Yankees game?",
        "Will Apple stock go up next week?",
    ],
}


@dataclass
class LoadResult:
    query: str
    user_id: str
    state: str
    answer: str
    latency_ms: float
    cache_tier: str
    served_from_cache: bool
    ok: bool = True
    error: str = ""


def _pctl(values: Iterable[float], pct: float) -> float:
    seq = sorted(values)
    if not seq:
        return 0.0
    if len(seq) == 1:
        return seq[0]
    rank = max(0, min(len(seq) - 1, round((pct / 100.0) * (len(seq) - 1))))
    return seq[rank]


async def _run_once(
    pipeline: VOLTAPipeline,
    query: str,
    user_id: str,
    semaphore: asyncio.Semaphore,
) -> LoadResult:
    async with semaphore:
        t0 = time.perf_counter()
        try:
            result = await pipeline.run(query, user_id=user_id)
            return LoadResult(
                query=query,
                user_id=user_id,
                state=result.decision.state.value,
                answer=result.decision.final_answer.strip(),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                cache_tier=result.cache_tier,
                served_from_cache=result.served_from_cache,
            )
        except Exception as exc:  # Load tests must capture failures rather than abort the whole run.
            return LoadResult(
                query=query,
                user_id=user_id,
                state="ERROR",
                answer="",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                cache_tier="error",
                served_from_cache=False,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )


def _render(results: list[LoadResult], started_at: float, finished_at: float, pipeline: VOLTAPipeline) -> str:
    states = Counter(result.state for result in results)
    cache_hits = sum(1 for result in results if result.served_from_cache)
    latencies = [result.latency_ms for result in results]
    errors = [result for result in results if not result.ok]
    by_query: dict[str, list[LoadResult]] = defaultdict(list)
    for result in results:
        by_query[result.query].append(result)

    lines: list[str] = []
    lines.append("========================================================================")
    lines.append("  VOLTA Load Test Report")
    lines.append("========================================================================")
    lines.append(
        f"  Duration: {(finished_at - started_at):.2f}s  "
        f"Requests: {len(results)}  "
        f"Errors: {len(errors)}"
    )
    lines.append(
        f"  Rate limiter: {type(pipeline.rate_limiter).__name__}  "
        f"Cache backend: {'shared_exact' if getattr(pipeline.cache, '_shared_exact', None) else 'local_only'}"
    )
    lines.append(
        f"  Cache hit rate: {(cache_hits / len(results) * 100.0) if results else 0.0:.1f}%  "
        f"p50={statistics.median(latencies) if latencies else 0.0:.1f}ms  "
        f"p95={_pctl(latencies, 95):.1f}ms  "
        f"max={max(latencies) if latencies else 0.0:.1f}ms"
    )
    lines.append(f"  State distribution: {dict(states)}")

    for query, items in by_query.items():
        query_states = Counter(item.state for item in items)
        answers = Counter(item.answer[:140] for item in items if item.answer)
        consistency = (answers.most_common(1)[0][1] / len(items) * 100.0) if answers else 0.0
        lines.append("")
        lines.append(f"  Query: {query}")
        lines.append(
            f"    count={len(items)}  cache_hits={sum(1 for item in items if item.served_from_cache)}  "
            f"consistency={consistency:.1f}%"
        )
        lines.append(f"    states={dict(query_states)}")
        if answers:
            top_answer, top_count = answers.most_common(1)[0]
            lines.append(f"    top_answer[{top_count}]={top_answer!r}")
        if any(not item.ok for item in items):
            lines.append(f"    sample_error={next(item.error for item in items if not item.ok)!r}")

    return "\n".join(lines)


async def _main(args: argparse.Namespace) -> int:
    queries = list(_PROFILES[args.profile])
    rng = random.Random(args.seed)
    pipeline = VOLTAPipeline()
    semaphore = asyncio.Semaphore(max(1, args.concurrency))

    tasks = []
    started_at = time.perf_counter()
    for i in range(args.requests):
        query = rng.choice(queries)
        user_id = f"{args.user_prefix}-{i % max(1, args.users)}"
        tasks.append(_run_once(pipeline, query, user_id, semaphore))

    results = await asyncio.gather(*tasks)
    finished_at = time.perf_counter()

    report = _render(results, started_at, finished_at, pipeline)
    print(report)

    if args.json_out:
        payload = {
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_seconds": finished_at - started_at,
            "requests": len(results),
            "results": [asdict(result) for result in results],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2))
        print(f"\nJSON report written to {args.json_out}")
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run concurrent in-process load against VOLTA.")
    parser.add_argument("--requests", type=int, default=50, help="Total number of requests to send.")
    parser.add_argument("--concurrency", type=int, default=10, help="Maximum in-flight requests.")
    parser.add_argument("--users", type=int, default=10, help="Distinct user IDs to simulate.")
    parser.add_argument("--profile", choices=sorted(_PROFILES), default="mixed", help="Query mix to use.")
    parser.add_argument("--user-prefix", default="load-user", help="Prefix for simulated user IDs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeatable query selection.")
    parser.add_argument("--json-out", default="", help="Optional path to save raw results as JSON.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main(_parse_args())))
