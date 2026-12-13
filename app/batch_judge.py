"""Batch judging selection helpers.

Recording or importing many traces leaves a backlog of unjudged runs;
judging them one click at a time does not scale. ``POST
/traces/judge-all`` (see app/main.py) walks that backlog oldest first
with a caller-set limit, so one request cannot spend unbounded LLM
judge calls. These helpers define what "needs judging" means.
"""
from __future__ import annotations

from .models import StepType, Trace


def output_steps(trace: Trace):
    return [s for s in trace.steps if s.type == StepType.output]


def needs_judging(trace: Trace) -> bool:
    """True when an output step has no judge verdict yet.

    Non-output steps are ignored: after judging they carry a result
    with ``passed=None`` (nothing to judge), which must not make a
    fully judged trace look unjudged forever. A trace with no output
    steps never needs judging.
    """
    return any(
        s.judge_result is None or s.judge_result.passed is None
        for s in output_steps(trace)
    )


def flagged_claim_count(trace: Trace) -> int:
    return sum(
        len(s.judge_result.flagged_claims)
        for s in trace.steps
        if s.judge_result
    )
