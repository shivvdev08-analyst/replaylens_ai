"""Step-type breakdown: where do latency and cost actually go?

Per-trace percentiles say a run was slow; they do not say whether the
retrieval, a tool call, or the model output ate the time. This module
aggregates recorded steps by type (prompt/tool/retrieval/output):
counts, total/average latency and cost, each type's share of the
totals, latency/cost distributions (p50/p95/p99, reusing
app/percentiles.py), and judged/flagged counts. It also lists the
slowest and most expensive individual steps, with each step's share
of its own trace, so the worst offenders can be opened directly.

Honest scope: latency/cost are exactly what the agent reported per
step. A step recorded with 0 ms / $0 may mean "instant/free" or
"not reported" -- ReplayLens cannot tell them apart, so zeros are
counted as reported and the response note says so. Shares are null
(not 0) when the total they would divide by is zero.
"""
from __future__ import annotations

from .models import StepType
from .percentiles import distribution

_PREVIEW_CHARS = 120


def _share(part: float, total: float) -> float | None:
    return round(part / total, 3) if total > 0 else None


def _step_row(trace, step, trace_latency: float, trace_cost: float) -> dict:
    preview = step.content
    if len(preview) > _PREVIEW_CHARS:
        preview = preview[:_PREVIEW_CHARS].rstrip() + "…"
    judged = bool(step.judge_result and step.judge_result.passed is not None)
    return {
        "trace_id": trace.id,
        "agent_name": trace.agent_name,
        "step_id": step.id,
        "type": step.type.value,
        "content_preview": preview,
        "latency_ms": round(step.latency_ms, 1),
        "cost_usd": round(step.cost, 6),
        "share_of_trace_latency": _share(step.latency_ms, trace_latency),
        "share_of_trace_cost": _share(step.cost, trace_cost),
        "judged": judged,
        "flagged": bool(judged and step.judge_result.passed is False),
        "flagged_claims": (
            len(step.judge_result.flagged_claims) if step.judge_result else 0
        ),
    }


def step_breakdown(traces, agent_name: str | None = None,
                   tag: str | None = None, limit: int = 10) -> dict:
    """Aggregate steps by type over (optionally filtered) traces.

    ``agent_name`` is a case-insensitive substring, ``tag`` an exact
    tag match (tags are normalised on ingestion). ``limit`` caps the
    slowest/most-expensive step lists.
    """
    selected = [
        t for t in traces
        if (agent_name is None
            or agent_name.lower() in t.agent_name.lower())
        and (tag is None or tag in t.tags)
    ]
    pairs = [(t, s) for t in selected for s in t.steps]
    total_latency = sum(s.latency_ms for _, s in pairs)
    total_cost = sum(s.cost for _, s in pairs)

    by_type = []
    for step_type in StepType:
        typed = [(t, s) for t, s in pairs if s.type == step_type]
        steps = [s for _, s in typed]
        type_latency = sum(s.latency_ms for s in steps)
        type_cost = sum(s.cost for s in steps)
        judged = [s for s in steps
                  if s.judge_result and s.judge_result.passed is not None]
        by_type.append({
            "type": step_type.value,
            "steps": len(steps),
            "traces": len({t.id for t, _ in typed}),
            "total_latency_ms": round(type_latency, 1),
            "latency_share": _share(type_latency, total_latency),
            "avg_latency_ms": (
                round(type_latency / len(steps), 1) if steps else None),
            "latency_ms": distribution(
                [s.latency_ms for s in steps], ndigits=1),
            "total_cost_usd": round(type_cost, 6),
            "cost_share": _share(type_cost, total_cost),
            "avg_cost_usd": (
                round(type_cost / len(steps), 6) if steps else None),
            "cost_usd": distribution([s.cost for s in steps], ndigits=6),
            "judged_steps": len(judged),
            "flagged_steps": sum(
                1 for s in judged if s.judge_result.passed is False),
            "flagged_claims": sum(
                len(s.judge_result.flagged_claims)
                for s in steps if s.judge_result),
        })

    trace_totals = {
        t.id: (sum(s.latency_ms for s in t.steps),
               sum(s.cost for s in t.steps))
        for t in selected
    }

    def rows(key):
        ordered = sorted(pairs, key=lambda p: getattr(p[1], key),
                         reverse=True)
        return [
            _step_row(t, s, *trace_totals[t.id])
            for t, s in ordered[:limit]
        ]

    return {
        "total_traces": len(selected),
        "total_steps": len(pairs),
        "total_latency_ms": round(total_latency, 1),
        "total_cost_usd": round(total_cost, 6),
        "by_type": by_type,
        "slowest_steps": rows("latency_ms"),
        "most_expensive_steps": rows("cost"),
        "note": (
            "Latency/cost are as reported by the agent per step; a "
            "0 ms / $0 step may mean not reported rather than free. "
            "Shares are null when the total is zero."
        ),
    }
