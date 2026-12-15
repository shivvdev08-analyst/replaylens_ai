"""Repeat-run flakiness: same agent, same question, different verdict?

A pass rate over different questions hides non-determinism. If the
same agent answers the identical input five times and the judge passes
three and flags two, that input is flaky -- a prompt/model change (or
temperature) made the answer unstable, and a single green run proves
nothing. This groups traces by (agent_name, normalised input) and
reports groups run at least ``min_runs`` times: verdict split,
inconsistency (minority-verdict share: 0 = always same verdict,
0.5 = coin flip), groundedness spread, distinct answers, and
latency/cost spread as reported.

Honest scope: grouping is exact after normalisation (case, whitespace
and trailing punctuation folded) -- paraphrased questions are different
groups, so this finds flakiness only where the same input was actually
re-run (regression replays, retries, eval repeats). Unjudged runs never
count as pass or fail; a group needs two judged runs before it can be
called inconsistent, and pass rate is null until a run is judged.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .models import StepType

_PREVIEW_CHARS = 120


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip("?.! ")


def _run_outcome(trace) -> dict:
    judged = [s for s in trace.steps
              if s.type == StepType.output and s.judge_result
              and s.judge_result.passed is not None]
    if not judged:
        verdict = "unjudged"
    elif any(s.judge_result.passed is False for s in judged):
        verdict = "flagged"
    else:
        verdict = "passed"
    scores = [s.judge_result.groundedness_score for s in judged
              if s.judge_result.groundedness_score is not None]
    answers = {_normalise(s.content) for s in trace.steps
               if s.type == StepType.output}
    return {
        "verdict": verdict,
        "groundedness": (sum(scores) / len(scores)) if scores else None,
        "latency_ms": sum(s.latency_ms for s in trace.steps),
        "cost_usd": sum(s.cost for s in trace.steps),
        "answers": answers,
    }


def _spread(values, digits):
    if not values:
        return {"min": None, "max": None, "avg": None, "spread": None}
    return {
        "min": round(min(values), digits),
        "max": round(max(values), digits),
        "avg": round(sum(values) / len(values), digits),
        "spread": round(max(values) - min(values), digits),
    }


def flakiness(traces, agent_name: str | None = None,
              tag: str | None = None, min_runs: int = 2,
              limit: int = 20) -> dict:
    """Verdict consistency over repeated (agent, input) runs.

    ``agent_name`` is a case-insensitive substring, ``tag`` an exact
    tag match. Groups are sorted most inconsistent first.
    """
    selected = [
        t for t in traces
        if (agent_name is None
            or agent_name.lower() in t.agent_name.lower())
        and (tag is None or tag in t.tags)
    ]
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for trace in selected:
        groups[(trace.agent_name, _normalise(trace.input))].append(trace)

    rows = []
    for (agent, _key), runs in groups.items():
        if len(runs) < min_runs:
            continue
        outcomes = [_run_outcome(t) for t in runs]
        passed = sum(1 for o in outcomes if o["verdict"] == "passed")
        flagged = sum(1 for o in outcomes if o["verdict"] == "flagged")
        judged = passed + flagged
        preview = runs[0].input
        if len(preview) > _PREVIEW_CHARS:
            preview = preview[:_PREVIEW_CHARS].rstrip() + "…"
        rows.append({
            "agent_name": agent,
            "input_preview": preview,
            "runs": len(runs),
            "judged_runs": judged,
            "passed_runs": passed,
            "flagged_runs": flagged,
            "unjudged_runs": len(runs) - judged,
            "pass_rate": round(passed / judged, 3) if judged else None,
            # Minority-verdict share; null until 2 judged runs exist,
            # because one verdict cannot disagree with itself.
            "inconsistency": (
                round(min(passed, flagged) / judged, 3)
                if judged >= 2 else None),
            "inconsistent": passed > 0 and flagged > 0,
            "distinct_answers": len(
                set().union(*(o["answers"] for o in outcomes))),
            "groundedness": _spread(
                [o["groundedness"] for o in outcomes
                 if o["groundedness"] is not None], 3),
            "latency_ms_per_run": _spread(
                [o["latency_ms"] for o in outcomes], 1),
            "cost_usd_per_run": _spread(
                [o["cost_usd"] for o in outcomes], 6),
            "trace_ids": [t.id for t in runs],
            "first_seen": min(t.created_at for t in runs).isoformat(),
            "last_seen": max(t.created_at for t in runs).isoformat(),
        })
    rows.sort(key=lambda r: (
        not r["inconsistent"],
        -(r["inconsistency"] or 0),
        -r["runs"],
        r["agent_name"],
    ))
    comparable = [r for r in rows if r["judged_runs"] >= 2]
    inconsistent = [r for r in rows if r["inconsistent"]]
    return {
        "total_traces": len(selected),
        "repeated_groups": len(rows),
        "traces_in_repeated_groups": sum(r["runs"] for r in rows),
        "comparable_groups": len(comparable),
        "inconsistent_groups": len(inconsistent),
        # Null, not 0, when no repeated input has two judged runs:
        # absence of repeats is not evidence of stability.
        "inconsistent_group_rate": (
            round(len(inconsistent) / len(comparable), 3)
            if comparable else None),
        "groups": rows[:limit],
        "note": (
            "Groups are exact (agent, normalised input) repeats; "
            "paraphrased questions form separate groups. Inconsistency "
            "is the minority-verdict share (0 = stable, 0.5 = coin "
            "flip) and needs two judged runs. Latency/cost as reported."
        ),
    }
