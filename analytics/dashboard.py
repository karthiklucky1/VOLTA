"""
VOLTA Analytics Dashboard
─────────────────────────
Formats runtime metrics, feedback, drift, and learned trust into a
compact operator-facing console dashboard.
"""

from __future__ import annotations

from collections import defaultdict


class AnalyticsDashboard:
    def render(
        self,
        metrics: dict,
        feedback_records: list[dict],
        drift_events: list[dict],
        trust_snapshot: dict,
    ) -> str:
        counters = metrics.get("counters", {})
        timings = metrics.get("timings", {})

        total_queries = int(counters.get("pipeline.query.total", 0))
        rejected = int(counters.get("pipeline.query.rejected", 0))
        rate_limited = int(sum(
            value for key, value in counters.items()
            if key.startswith("pipeline.query.rate_limited")
        ))

        cache_hits = int(sum(
            value for key, value in counters.items()
            if key.startswith("cache.lookup.hit")
        ))
        cache_misses = int(counters.get("cache.lookup.miss", 0))
        cache_total = cache_hits + cache_misses
        cache_hit_rate = (cache_hits / cache_total * 100.0) if cache_total else 0.0

        state_counts = self._collect_tagged_counts(counters, "pipeline.query.state", "state")
        agent_success = self._collect_tagged_counts(counters, "verification.agent.success", "agent")
        agent_error = self._collect_tagged_counts(counters, "verification.agent.error", "agent")
        agent_timeout = self._collect_tagged_counts(counters, "verification.agent.timeout", "agent")
        agent_skipped = self._collect_tagged_counts(counters, "verification.agent.skipped", "agent")

        feedback_total = len(feedback_records)
        feedback_wrong = sum(1 for record in feedback_records if record.get("user_feedback") == "wrong")
        feedback_right = sum(1 for record in feedback_records if record.get("user_feedback") == "correct")
        corrected = sum(1 for record in feedback_records if record.get("was_corrected"))

        trust_sources = sorted(
            trust_snapshot.get("sources", []),
            key=lambda row: (row.get("positive", 0) - row.get("negative", 0), row.get("positive", 0)),
            reverse=True,
        )[:3]

        lines = []
        lines.append("========================================================================")
        lines.append("  VOLTA Analytics Dashboard")
        lines.append("========================================================================")
        lines.append(
            f"  Queries: total={total_queries} rejected={rejected} rate_limited={rate_limited}"
        )
        lines.append(
            f"  Cache: hits={cache_hits} misses={cache_misses} hit_rate={cache_hit_rate:.1f}%"
        )

        latency_line = self._render_latency_line(timings)
        if latency_line:
            lines.append(f"  Latency: {latency_line}")

        if state_counts:
            state_summary = "  ".join(
                f"{state}={count}" for state, count in sorted(
                    state_counts.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            )
            lines.append(f"  States: {state_summary}")

        if agent_success or agent_error or agent_timeout or agent_skipped:
            lines.append("  Agents:")
            for agent in sorted(set(agent_success) | set(agent_error) | set(agent_timeout) | set(agent_skipped)):
                lines.append(
                    f"    {agent}: ok={int(agent_success.get(agent, 0))} "
                    f"err={int(agent_error.get(agent, 0))} "
                    f"timeout={int(agent_timeout.get(agent, 0))} "
                    f"skipped={int(agent_skipped.get(agent, 0))}"
                )

        lines.append(
            f"  Feedback: records={feedback_total} corrected={corrected} "
            f"thumbs_up={feedback_right} thumbs_down={feedback_wrong}"
        )
        lines.append(f"  Drift: events={len(drift_events)}")

        if trust_sources:
            lines.append("  Learned Trust:")
            for row in trust_sources:
                lines.append(
                    f"    {row['key']}: +{row.get('positive', 0):.2f} "
                    f"/ -{row.get('negative', 0):.2f}"
                )

        return "\n".join(lines)

    @staticmethod
    def _collect_tagged_counts(counters: dict, prefix: str, tag_name: str) -> dict[str, float]:
        rows: dict[str, float] = defaultdict(float)
        for key, value in counters.items():
            if not key.startswith(prefix):
                continue
            tag_value = AnalyticsDashboard._extract_tag(key, tag_name)
            if tag_value:
                rows[tag_value] += value
        return rows

    @staticmethod
    def _extract_tag(metric_key: str, tag_name: str) -> str:
        if "|" not in metric_key:
            return ""
        _, tag_blob = metric_key.split("|", 1)
        for piece in tag_blob.split(","):
            if piece.startswith(f"{tag_name}="):
                return piece.split("=", 1)[1]
        return ""

    @staticmethod
    def _render_latency_line(timings: dict) -> str:
        interesting = []
        for key, value in timings.items():
            if not key.startswith("pipeline.query.latency_ms"):
                continue
            path = AnalyticsDashboard._extract_tag(key, "path") or "unknown"
            interesting.append((path, value.get("avg", 0.0), value.get("max", 0.0)))
        if not interesting:
            return ""
        interesting.sort(key=lambda item: item[0])
        return "  ".join(
            f"{path}:avg={avg:.1f}ms max={mx:.1f}ms"
            for path, avg, mx in interesting
        )
