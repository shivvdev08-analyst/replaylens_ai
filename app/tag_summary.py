"""Tag summary: compare tagged groups of traces side by side.

Tags label runs by environment, prompt version, experiment or incident
(``prod``, ``prompt-v2``, ...), and ``GET /traces?tag=`` filters one
group -- but comparing groups meant filtering repeatedly and doing the
arithmetic by hand. This module aggregates every tag in one pass:
trace/agent counts, judge pass rate and average groundedness over
judged output steps, flagged claims, and latency/cost as reported.

A trace with several tags counts once in each of its tags, so per-tag
trace counts can sum to more than the total trace count; the response
says so. Quality fields are ``null`` for a tag with no judged output
steps, never an invented 0, and quality sorts put unjudged tags last.
"""
from __future__ import annotations

from .models import Trace

SORTS = frozenset({"traces", "pass_rate", "flagged_claims", "tag"})


def summarize_tags(
    traces: list[Trace],
    *,
    sort: str = "traces",
    limit: int = 50,
) -> dict:
    """Aggregate traces per tag, most-used first by default."""
    groups: dict[str, dict] = {}
    untagged = 0
    for trace in traces:
        if not trace.tags:
            untagged += 1
            continue
        for tag in trace.tags:
            group = groups.get(tag)
            if group is None:
                group = groups[tag] = {
                    "tag": tag,
                    "traces": 0,
                    "agents": set(),
                    "judged_output_steps": 0,
                    "passed_steps": 0,
                    "flagged_steps": 0,
                    "flagged_claims": 0,
                    "_groundedness": [],
                    "total_latency_ms": 0.0,
                    "total_cost_usd": 0.0,
                    "last_seen": trace.created_at,
                }
            group["traces"] += 1
            group["agents"].add(trace.agent_name)
            if trace.created_at > group["last_seen"]:
                group["last_seen"] = trace.created_at
            for step in trace.steps:
                group["total_latency_ms"] += step.latency_ms or 0.0
                group["total_cost_usd"] += step.cost or 0.0
                result = step.judge_result
                if step.type != "output" or not result \
                        or result.passed is None:
                    continue
                group["judged_output_steps"] += 1
                if result.passed:
                    group["passed_steps"] += 1
                else:
                    group["flagged_steps"] += 1
                group["flagged_claims"] += len(result.flagged_claims)
                if result.groundedness_score is not None:
                    group["_groundedness"].append(result.groundedness_score)

    rows = []
    for group in groups.values():
        judged = group["judged_output_steps"]
        scores = group.pop("_groundedness")
        rows.append({
            **group,
            "agents": sorted(group["agents"]),
            "pass_rate": (round(group["passed_steps"] / judged, 4)
                          if judged else None),
            "avg_groundedness": (round(sum(scores) / len(scores), 4)
                                 if scores else None),
            "total_latency_ms": round(group["total_latency_ms"], 2),
            "total_cost_usd": round(group["total_cost_usd"], 6),
            "last_seen": group["last_seen"].isoformat(),
        })

    if sort == "pass_rate":
        # Unjudged tags last, never best or worst.
        rows.sort(key=lambda r: (r["pass_rate"] is None,
                                 -(r["pass_rate"] or 0.0),
                                 -r["traces"], r["tag"]))
    elif sort == "flagged_claims":
        rows.sort(key=lambda r: (-r["flagged_claims"], -r["traces"],
                                 r["tag"]))
    elif sort == "tag":
        rows.sort(key=lambda r: r["tag"])
    else:  # traces
        rows.sort(key=lambda r: (-r["traces"], r["tag"]))

    return {
        "total_tags": len(rows),
        "total_traces": len(traces),
        "untagged_traces": untagged,
        "returned": min(len(rows), limit),
        "tags": rows[:limit],
        "note": "A trace with several tags counts once in each tag, so "
                "per-tag trace counts can sum to more than total_traces. "
                "Pass rate and groundedness are null until output steps "
                "are judged; latency/cost are as reported by the agent.",
    }
