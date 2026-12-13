"""Pairwise trace diff: what changed between two recorded runs?

Aggregate agent comparison answers "which agent is better overall"; this
answers the debugging question "I changed the prompt/model — what exactly
changed in this run?" Steps are aligned by position (sequence order as
stored), so an inserted step shifts the alignment of later steps; that is
stated in the response (``alignment``) rather than hidden. Latency and
cost are as reported by the agent, like everywhere else. Judge fields are
null when a step was never judged — never treated as passed or failed.
"""
from __future__ import annotations

from collections import Counter

from .models import Step, Trace


def _summary(trace: Trace) -> dict:
    judged = [
        s.judge_result for s in trace.steps
        if s.judge_result is not None
        and s.judge_result.groundedness_score is not None
    ]
    failure_types: Counter[str] = Counter()
    flagged = 0
    for result in judged:
        flagged += len(result.flagged_claims)
        failure_types.update(f.kind for f in result.flagged_claims)
    return {
        "id": trace.id,
        "agent_name": trace.agent_name,
        "input": trace.input,
        "status": trace.status,
        "steps": len(trace.steps),
        "total_latency_ms": round(
            sum(s.latency_ms for s in trace.steps), 3
        ),
        "total_cost_usd": round(sum(s.cost for s in trace.steps), 6),
        "judged_output_steps": len(judged),
        "flagged_claims": flagged,
        "failure_types": dict(sorted(failure_types.items())),
        "avg_groundedness": (
            round(
                sum(r.groundedness_score or 0 for r in judged) / len(judged),
                3,
            )
            if judged else None
        ),
    }


def _judge_view(step: Step | None) -> dict:
    result = step.judge_result if step else None
    if result is None:
        return {
            "passed": None, "groundedness_score": None,
            "flagged_kinds": [],
        }
    return {
        "passed": result.passed,
        "groundedness_score": result.groundedness_score,
        "flagged_kinds": [f.kind for f in result.flagged_claims],
    }


def _step_diff(index: int, a: Step | None, b: Step | None) -> dict:
    if a is None:
        change = "added"
    elif b is None:
        change = "removed"
    elif (
        a.type == b.type and a.content == b.content
        and a.evidence_chunks == b.evidence_chunks
    ):
        change = "unchanged"
    else:
        change = "changed"
    return {
        "index": index,
        "change": change,
        "type_a": a.type.value if a else None,
        "type_b": b.type.value if b else None,
        "content_a": a.content if a else None,
        "content_b": b.content if b else None,
        "evidence_changed": bool(
            a and b and a.evidence_chunks != b.evidence_chunks
        ),
        "latency_delta_ms": round(
            (b.latency_ms if b else 0) - (a.latency_ms if a else 0), 3
        ),
        "cost_delta_usd": round(
            (b.cost if b else 0) - (a.cost if a else 0), 6
        ),
        "judge_a": _judge_view(a),
        "judge_b": _judge_view(b),
    }


def diff_traces(a: Trace, b: Trace) -> dict:
    """Diff trace ``b`` against baseline trace ``a`` (deltas are b - a)."""
    summary_a, summary_b = _summary(a), _summary(b)
    grounded_a = summary_a["avg_groundedness"]
    grounded_b = summary_b["avg_groundedness"]
    steps = [
        _step_diff(
            i,
            a.steps[i] if i < len(a.steps) else None,
            b.steps[i] if i < len(b.steps) else None,
        )
        for i in range(max(len(a.steps), len(b.steps)))
    ]
    return {
        "alignment": "by step position (sequence order); an inserted "
                     "step shifts later alignment",
        "agent_changed": a.agent_name != b.agent_name,
        "input_changed": a.input != b.input,
        "status_a": a.status,
        "status_b": b.status,
        "a": summary_a,
        "b": summary_b,
        "deltas": {
            "steps": summary_b["steps"] - summary_a["steps"],
            "total_latency_ms": round(
                summary_b["total_latency_ms"]
                - summary_a["total_latency_ms"], 3
            ),
            "total_cost_usd": round(
                summary_b["total_cost_usd"] - summary_a["total_cost_usd"], 6
            ),
            "flagged_claims": (
                summary_b["flagged_claims"] - summary_a["flagged_claims"]
            ),
            # Null when either side was never judged: an unjudged run is
            # not 0.0 grounded, so no delta can honestly be reported.
            "avg_groundedness": (
                round(grounded_b - grounded_a, 3)
                if grounded_a is not None and grounded_b is not None
                else None
            ),
        },
        "steps": steps,
        "changed_steps": sum(1 for s in steps if s["change"] != "unchanged"),
    }
