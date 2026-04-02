"""
VOLTA v2 — Verification-Orchestrated LLM Architecture
Demo Runner
──────────────────────────────────────────────────────
Demonstrates 8 pipeline scenarios covering all 5 query paths:

  VOLTA path:
    1. Factual answer           → VERIFIED
    2. Incorrect answer         → UPDATED
    3. Opinion query            → CONFLICTING or VERIFIED
    4. Cache hit                → 0.3ms from exact cache
    5. Unable to verify         → UNABLE_TO_VERIFY

  New specialised paths:
    6. Coding question          → COMMUNITY_PENDING + vote demo
    7. Personal advice (diet)   → GUIDELINE_ALIGNED
    8. Creative request         → GENERATED
"""

from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

import asyncio
import sys
import os

# ---------------------------------------------------------------------------
# Make project root importable (works from any CWD)
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))

from pipeline import VOLTAPipeline
from utils.logging import get_logger, log_separator, PIPELINE_SEPARATOR
from config import CONFIG

logger = get_logger("demo")


# ---------------------------------------------------------------------------
# Demo scenarios
# ---------------------------------------------------------------------------

DEMO_SCENARIOS = [
    # ── VOLTA path ──────────────────────────────────────────────────────
    {
        "id":    1,
        "label": "Factual Answer → VERIFIED  [VOLTA path]",
        "query": "What is the capital of France?",
        "expect": "VERIFIED — Wikipedia confirms Paris",
        "path":  "VOLTA",
    },
    {
        "id":    2,
        "label": "Incorrect Answer → UPDATED  [VOLTA path]",
        "query": "Who is the current CEO of OpenAI?",
        "expect": "UPDATED — evidence corrects draft if wrong",
        "path":  "VOLTA",
    },
    {
        "id":    3,
        "label": "Opinion Query → CONFLICTING  [VOLTA path]",
        "query": "What is the best programming language to learn?",
        "expect": "CONFLICTING or VERIFIED — routes through Agent A→B→C",
        "path":  "VOLTA",
    },
    {
        "id":    4,
        "label": "Cache Hit → 0.3ms  [VOLTA path]",
        "query": "What is the capital of France?",
        "expect": "Exact cache hit — instant response",
        "path":  "VOLTA (cache)",
    },
    {
        "id":    5,
        "label": "Unable to Verify → UNABLE_TO_VERIFY  [VOLTA path]",
        "query": "What is the exact composition of dark matter?",
        "expect": "UNABLE_TO_VERIFY — no confident evidence found",
        "path":  "VOLTA",
    },
    # ── New specialised paths ────────────────────────────────────────────
    {
        "id":    6,
        "label": "Coding Question → COMMUNITY_PENDING  [CODING path]",
        "query": "How do I reverse a string in Python?",
        "expect": "COMMUNITY_PENDING — routed to community verification, not web agents",
        "path":  "CODING",
    },
    {
        "id":    7,
        "label": "Personal Advice → GUIDELINE_ALIGNED  [PERSONAL path]",
        "query": "What is a good diet plan for weight loss?",
        "expect": "GUIDELINE_ALIGNED — checked against health guidelines via Wikipedia",
        "path":  "PERSONAL",
    },
    {
        "id":    8,
        "label": "Creative Request → GENERATED  [CREATIVE path]",
        "query": "Write a short poem about artificial intelligence",
        "expect": "GENERATED — no verification, pure generation",
        "path":  "CREATIVE",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _section_header(scenario: dict) -> None:
    print()
    print(PIPELINE_SEPARATOR)
    print(f"  SCENARIO {scenario['id']}: {scenario['label']}")
    print(f"  Path:     {scenario.get('path','VOLTA')}")
    print(f"  Expected: {scenario['expect']}")
    print(PIPELINE_SEPARATOR)


def _section_footer(result) -> None:
    print()
    print(f"  ── Result Summary ──────────────────────────────────────")
    print(f"  State:       {result.decision.state.value}")
    print(f"  Cache:       {result.cache_tier} {'(HIT)' if result.served_from_cache else '(miss)'}")
    print(f"  Verify mode: {result.verification_mode.value}")
    print(f"  Latency:     {result.latency_ms:.1f}ms")
    if not result.served_from_cache:
        print(f"  Draft conf:  {result.draft.sequence_confidence:.3f}")
        print(f"  Trust score: {result.decision.trust_score:.3f}")
    if result.decision.corrected_spans:
        print(f"  Corrected:   {result.decision.corrected_spans}")
    print()


# ---------------------------------------------------------------------------
# Background maintenance demo
# ---------------------------------------------------------------------------

async def _run_background_demo(pipeline: VOLTAPipeline) -> None:
    print()
    print(PIPELINE_SEPARATOR)
    print("  BACKGROUND MAINTENANCE DEMO")
    print(PIPELINE_SEPARATOR)
    report = await pipeline.background.run_cycle()
    print(f"  Maintenance report: {report.summary()}")
    print()


# ---------------------------------------------------------------------------
# Feedback store demo
# ---------------------------------------------------------------------------

def _print_feedback_summary(pipeline: VOLTAPipeline) -> None:
    records = pipeline.feedback.read_all()
    if not records:
        return
    print(PIPELINE_SEPARATOR)
    print("  FEEDBACK STORE — Pipeline Log")
    print(PIPELINE_SEPARATOR)
    for r in records:
        corrected = "YES" if r["was_corrected"] else "no"
        print(
            f"  [{r['decision_state']:20s}] corrected={corrected:3s}  "
            f"query={r['query'][:50]!r}"
        )
    print()


def _print_dashboard(pipeline: VOLTAPipeline) -> None:
    print(pipeline.render_dashboard())
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    print()
    print("=" * 72)
    print("  VOLTA — Verification-Orchestrated LLM Architecture")
    print("  Production Demo")
    print("=" * 72)

    # Clear feedback store so each run starts fresh
    with open(CONFIG.feedback_store_path, "w"):
        pass
    with open(CONFIG.drift_store_path, "w"):
        pass

    pipeline = VOLTAPipeline()

    results = []
    for scenario in DEMO_SCENARIOS:
        _section_header(scenario)
        try:
            result = await pipeline.run(scenario["query"])
            _section_footer(result)
            results.append((scenario, result))
        except Exception as exc:
            logger.error(f"Scenario {scenario['id']} failed: {exc}")
            import traceback; traceback.print_exc()

    # Background maintenance cycle
    await _run_background_demo(pipeline)

    # Feedback summary
    _print_feedback_summary(pipeline)

    # Community vote demo for scenario 6
    print(PIPELINE_SEPARATOR)
    print("  COMMUNITY VOTE DEMO  (Scenario 6 — Coding path)")
    print(PIPELINE_SEPARATOR)
    print("  Simulating 5 users voting that the Python reverse answer works...")
    for i in range(5):
        badge = pipeline.vote(
            "How do I reverse a string in Python?", worked=True,
            note=f"User {i+1}: tested in Python 3.11, works fine"
        )
        print(f"  Vote {i+1}/5 → {badge}")
    print()

    _print_dashboard(pipeline)

    benchmark_report = await pipeline.run_benchmark()
    print(benchmark_report.render())
    print()

    # Final summary table
    print(PIPELINE_SEPARATOR)
    print("  FINAL SUMMARY")
    print(PIPELINE_SEPARATOR)
    print(f"  {'#':<4} {'Path':<14} {'Query':<40} {'State':<22} {'ms':>6}")
    print(f"  {'-'*4} {'-'*14} {'-'*40} {'-'*22} {'-'*6}")
    for s, r in results:
        print(
            f"  {s['id']:<4} {s.get('path','VOLTA')[:13]:<14} "
            f"{s['query'][:39]:<40} "
            f"{r.decision.state.value:<22} "
            f"{r.latency_ms:>6.1f}"
        )
    print()
    print("  ── What's New in v2 ─────────────────────────────────────")
    print("  • 5-path Query Router (VOLTA/CODING/PERSONAL/CREATIVE/CONVERSATIONAL)")
    print("  • Agent B routes by fact_type → Alpha Vantage, CricAPI, GNews, DDG")
    print("  • Community Verification Layer with voting thresholds")
    print("  • 5 new badge states: COMMUNITY_PENDING/VERIFIED, GUIDELINE_ALIGNED,")
    print("    REASONING_SHOWN, GENERATED")
    print("  • Add API keys to .env to activate live stock/cricket/news data")
    print()


if __name__ == "__main__":
    asyncio.run(main())
