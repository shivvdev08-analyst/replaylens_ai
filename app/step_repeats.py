"""Repeated steps: is an agent looping inside a single run?

A trace that records the same step again and again -- the same tool
call, the same retrieval query, the same output -- is the classic
agent-loop signature: a planner that never makes progress, a retry
with no backoff or changed input, or a tool result the agent ignores
and re-requests. Each repeat after the first burned the latency (and,
for model/tool steps, the cost) recorded on that step without adding
information, so this audit reports redundant steps and the latency /
cost reported on them.

Only repeats *within one trace* count, and only steps of the same
type with the same content after normalisation (case, whitespace and
punctuation folded). The same step in different traces is normal
reuse. Consecutive repeats are reported separately from scattered
ones: three identical tool calls back-to-back look like a stuck loop,
while the same call at steps 2 and 9 may be a legitimate re-check
after other work -- the positions are shown so a human can tell.

Honest scope: exact normalised matching, not semantic similarity --
a loop that rewords each attempt ("search refunds", "search refund
policy") is invisible here. Repetition is also sometimes correct
(polling a job status, retrying a flaky tool), so this is a review
queue, not a verdict that the agent is broken. Wasted latency/cost
are sums of the values the agent itself reported on the redundant
steps; steps recorded with 0 contribute 0, never an invented figure.
"""
from __future__ import annotations

import re
from collections import defaultdict

_PREVIEW_CHARS = 120
_WORD = re.compile(r"[a-z0-9]+")


def _normalise(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _PREVIEW_CHARS:
        return text[:_PREVIEW_CHARS].rstrip() + "…"
    return text


def _trace_repeats(trace, min_repeats: int) -> dict | None:
    """Repeat groups in one trace, or None when nothing repeats enough."""
    groups: dict[tuple[str, str], list[tuple[int, object]]] = defaultdict(list)
    for position, step in enumerate(trace.steps, start=1):
        normalised = _normalise(step.content)
        if normalised:  # punctuation-only content cannot be matched safely
            groups[(step.type.value, normalised)].append((position, step))

    rows = []
    for (step_type, _), occurrences in groups.items():
        if len(occurrences) < min_repeats:
            continue
        positions = [position for position, _ in occurrences]
        longest_run = run = 1
        for previous, current in zip(positions, positions[1:]):
            run = run + 1 if current == previous + 1 else 1
            longest_run = max(longest_run, run)
        redundant = occurrences[1:]  # first occurrence did the work
        rows.append({
            "type": step_type,
            "preview": _preview(occurrences[0][1].content),
            "occurrences": len(occurrences),
            "redundant_steps": len(redundant),
            "positions": positions,
            "longest_consecutive_run": longest_run,
            "consecutive": longest_run >= min_repeats,
            # As reported by the agent on the redundant steps.
            "wasted_latency_ms": round(
                sum(step.latency_ms for _, step in redundant), 3),
            "wasted_cost_usd": round(
                sum(step.cost for _, step in redundant), 6),
        })
    if not rows:
        return None
    rows.sort(key=lambda r: (-r["redundant_steps"],
                             -r["longest_consecutive_run"], r["preview"]))
    return {
        "trace_id": trace.id,
        "agent_name": trace.agent_name,
        "input_preview": _preview(trace.input),
        "tags": list(trace.tags),
        "steps": len(trace.steps),
        "repeat_groups": len(rows),
        "redundant_steps": sum(r["redundant_steps"] for r in rows),
        "max_occurrences": max(r["occurrences"] for r in rows),
        "longest_consecutive_run": max(
            r["longest_consecutive_run"] for r in rows),
        "wasted_latency_ms": round(
            sum(r["wasted_latency_ms"] for r in rows), 3),
        "wasted_cost_usd": round(
            sum(r["wasted_cost_usd"] for r in rows), 6),
        "groups": rows,
    }


def step_repeats(traces, *, agent_name: str | None = None,
                 tag: str | None = None, min_repeats: int = 2,
                 limit: int = 10) -> dict:
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    total_steps = sum(len(t.steps) for t in traces)
    affected = [row for t in traces
                if (row := _trace_repeats(t, min_repeats)) is not None]
    affected.sort(key=lambda r: (-r["redundant_steps"],
                                 -r["longest_consecutive_run"],
                                 -r["wasted_latency_ms"], r["trace_id"]))
    redundant_steps = sum(r["redundant_steps"] for r in affected)

    by_agent = []
    for agent in sorted({t.agent_name for t in traces}):
        agent_traces = [t for t in traces if t.agent_name == agent]
        agent_affected = [r for r in affected if r["agent_name"] == agent]
        by_agent.append({
            "agent_name": agent,
            "traces": len(agent_traces),
            "traces_with_repeats": len(agent_affected),
            "repeat_rate": round(
                len(agent_affected) / len(agent_traces), 3),
            "redundant_steps": sum(
                r["redundant_steps"] for r in agent_affected),
        })
    by_agent.sort(key=lambda a: (-a["repeat_rate"],
                                 -a["redundant_steps"], a["agent_name"]))

    if not traces:
        verdict = "no_traces"
    elif affected:
        verdict = "repeats_found"
    else:
        verdict = "no_repeats"
    return {
        "verdict": verdict,
        "min_repeats": min_repeats,
        "total_traces": len(traces),
        "traces_with_repeats": len(affected),
        # Null with no traces: 0% would claim a clean bill of health
        # from no data at all.
        "repeat_rate": (round(len(affected) / len(traces), 3)
                        if traces else None),
        "total_steps": total_steps,
        "repeat_groups": sum(r["repeat_groups"] for r in affected),
        "redundant_steps": redundant_steps,
        "redundant_step_rate": (round(redundant_steps / total_steps, 3)
                                if total_steps else None),
        "max_occurrences": max(
            (r["max_occurrences"] for r in affected), default=0),
        "longest_consecutive_run": max(
            (r["longest_consecutive_run"] for r in affected), default=0),
        "wasted_latency_ms": round(
            sum(r["wasted_latency_ms"] for r in affected), 3),
        "wasted_cost_usd": round(
            sum(r["wasted_cost_usd"] for r in affected), 6),
        "by_agent": by_agent,
        "worst_traces": affected[:limit],
        "note": (
            "Same type + same normalised content repeated within one "
            "trace; the first occurrence is kept, later ones are "
            "redundant. Consecutive repeats suggest a stuck loop, "
            "scattered repeats may be a legitimate re-check or retry "
            "-- positions are shown for review. Wasted latency/cost "
            "sum what the agent reported on redundant steps (0 when "
            "unreported). Reworded repeats are not detected."
        ),
    }
