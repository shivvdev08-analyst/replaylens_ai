"""Multi-agent comparison aggregation.

Groups recorded traces (and their regression tests/runs) by ``agent_name``
so two agents — or two versions of one agent recorded under different
names — can be compared on the same footing: judge pass rate, average
groundedness, flagged-claim kinds, latency, and cost.

Honest scope: this only aggregates what was recorded and judged. An agent
with no judged output steps gets ``pass_rate``/``avg_groundedness`` of
None rather than a misleading 0 or 1, and latency/cost are whatever the
agent reported in its step payloads. Aggregation is in Python over the
store interface (same MVP-scale choice as trace search); SQL push-down
is a later optimisation.
"""
from __future__ import annotations

from collections import defaultdict

from .models import RegressionRun, RegressionTest, Trace
from .percentiles import percentile, trace_totals

FAILURE_KINDS = (
    "invented_entity", "unsupported_number", "missing_evidence",
    "low_overlap", "low_relevance", "instruction_violation", "llm_flagged",
)

# sort key -> (field, reverse). None values (unjudged agents) always sort
# last for quality metrics so they never look like the best or worst agent.
SORTS = {
    "pass_rate": ("pass_rate", True),
    "avg_groundedness": ("avg_groundedness", True),
    "avg_relevance": ("avg_relevance", True),
    "avg_instruction_following": ("avg_instruction_following", True),
    "avg_latency_ms_per_trace": ("avg_latency_ms_per_trace", False),
    "avg_cost_per_trace_usd": ("avg_cost_per_trace_usd", False),
    "p95_latency_ms_per_trace": ("p95_latency_ms_per_trace", False),
    "p95_cost_per_trace_usd": ("p95_cost_per_trace_usd", False),
    "traces": ("traces", True),
    "agent_name": ("agent_name", False),
}


def _agent_stats(agent_name: str, traces: list[Trace],
                 tests: list[RegressionTest],
                 runs: list[RegressionRun]) -> dict:
    steps = [s for t in traces for s in t.steps]
    judged = [
        s for s in steps
        if s.judge_result and s.judge_result.passed is not None
    ]
    flagged = [
        s for s in judged
        if s.judge_result and s.judge_result.passed is False
    ]
    def _avg(field: str):
        # None = not applicable (no request / no detectable instruction);
        # excluded from the average, and the average itself is None when
        # no judged step was scored on this dimension.
        values = [
            getattr(s.judge_result, field) for s in judged
            if s.judge_result
            and getattr(s.judge_result, field) is not None
        ]
        return round(sum(values) / len(values), 3) if values else None

    def _pct(field: str, q: float, ndigits: int):
        value = percentile(trace_totals(traces, field), q)
        return round(value, ndigits) if value is not None else None

    scores = _avg("groundedness_score")
    total_latency = sum(s.latency_ms for s in steps)
    total_cost = sum(s.cost for s in steps)
    n_traces = len(traces)
    return {
        "agent_name": agent_name,
        "traces": n_traces,
        "steps": len(steps),
        "judged_output_steps": len(judged),
        "flagged_steps": len(flagged),
        "pass_rate": (
            round((len(judged) - len(flagged)) / len(judged), 3)
            if judged else None
        ),
        "avg_groundedness": scores,
        "avg_relevance": _avg("relevance_score"),
        "avg_instruction_following": _avg("instruction_following_score"),
        "flagged_claims": sum(
            len(s.judge_result.flagged_claims)
            for s in flagged if s.judge_result
        ),
        "failure_types": {
            kind: sum(
                1
                for s in flagged if s.judge_result
                for f in s.judge_result.flagged_claims
                if f.kind == kind
            )
            for kind in FAILURE_KINDS
        },
        "total_latency_ms": round(total_latency, 1),
        "avg_latency_ms_per_trace": (
            round(total_latency / n_traces, 1) if n_traces else 0
        ),
        "total_cost_usd": round(total_cost, 6),
        "avg_cost_per_trace_usd": (
            round(total_cost / n_traces, 6) if n_traces else 0
        ),
        # Tail latency/cost per run; None when the agent has no trace
        # with steps (nothing reported), so it sorts last, not fastest.
        "p50_latency_ms_per_trace": _pct("latency_ms", 50, 1),
        "p95_latency_ms_per_trace": _pct("latency_ms", 95, 1),
        "p95_cost_per_trace_usd": _pct("cost", 95, 6),
        "regression_tests": len(tests),
        "regression_runs": len(runs),
        "regression_runs_passed": sum(1 for r in runs if r.passed),
        "regression_pass_rate": (
            round(sum(1 for r in runs if r.passed) / len(runs), 3)
            if runs else None
        ),
    }


def compare_agents(traces: list[Trace],
                   regression_tests: list[RegressionTest] | None = None,
                   regression_runs: list[RegressionRun] | None = None,
                   sort: str = "pass_rate") -> list[dict]:
    """Per-agent stats for every agent with at least one trace.

    Agents known only from regression tests (trace deleted — not currently
    possible via the API) are not invented here. ``sort`` must be a key of
    SORTS; ties break by trace count (desc) then agent name, so ordering
    is deterministic.
    """
    if sort not in SORTS:
        raise ValueError(f"unknown sort: {sort!r}")
    tests_by_agent: dict[str, list[RegressionTest]] = defaultdict(list)
    test_agent: dict[str, str] = {}
    for test in regression_tests or []:
        tests_by_agent[test.agent_name].append(test)
        test_agent[test.id] = test.agent_name
    runs_by_agent: dict[str, list[RegressionRun]] = defaultdict(list)
    for run in regression_runs or []:
        agent = test_agent.get(run.regression_test_id)
        if agent is not None:
            runs_by_agent[agent].append(run)

    traces_by_agent: dict[str, list[Trace]] = defaultdict(list)
    for trace in traces:
        traces_by_agent[trace.agent_name].append(trace)

    rows = [
        _agent_stats(
            name, agent_traces,
            tests_by_agent.get(name, []), runs_by_agent.get(name, []),
        )
        for name, agent_traces in traces_by_agent.items()
    ]

    field, reverse = SORTS[sort]
    # Deterministic base order, then stable sort by the chosen field with
    # None last regardless of direction.
    rows.sort(key=lambda r: (-r["traces"], r["agent_name"]))
    if field != "agent_name":
        rows.sort(
            key=lambda r: (r[field] is None, r[field]),
            reverse=False,
        )
        if reverse:
            valued = [r for r in rows if r[field] is not None]
            unvalued = [r for r in rows if r[field] is None]
            valued.sort(key=lambda r: r[field], reverse=True)
            rows = valued + unvalued
    else:
        rows.sort(key=lambda r: r["agent_name"])
    return rows
