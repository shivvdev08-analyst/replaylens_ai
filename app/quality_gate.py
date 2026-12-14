"""CI quality gate over judged traces (v1.16.0).

Metrics and the trend view *show* quality; a gate *decides*. After a
prompt or model change, a pipeline can ask one question — "are the
recent judged runs good enough?" — and fail the build if not, instead
of a human eyeballing a dashboard.

Semantics, deliberately strict about missing data:

- Scope is the most recent ``last_n_traces`` traces (optionally one
  agent, substring match), because a gate should judge the current
  agent, not average in last month's runs. Traces arrive newest
  first (the store's order).
- Every threshold the caller sets becomes a named check with its
  actual value. A check whose actual value cannot be computed (no
  judged output steps, no regression runs) is ``passed: null`` —
  never silently treated as passing.
- Overall ``status`` is ``passed`` only when every check passes,
  ``failed`` when any check fails, and ``insufficient_data`` when no
  check failed but at least one could not be evaluated (including
  fewer judged steps than ``min_judged_output_steps``). A gate that
  passes on no data would be worse than no gate.
- Latency/cost are as reported by the agent, like everywhere else in
  ReplayLens; the gate does not measure or estimate them.
"""
from __future__ import annotations

from .models import RegressionRun, Trace


def _check(name: str, threshold, actual, passed, detail: str) -> dict:
    return {
        "name": name,
        "threshold": threshold,
        "actual": actual,
        "passed": passed,
        "detail": detail,
    }


def evaluate_quality_gate(
    traces: list[Trace],
    regression_runs: list[RegressionRun],
    *,
    agent_name: str | None = None,
    last_n_traces: int | None = None,
    min_pass_rate: float | None = 0.8,
    min_avg_groundedness: float | None = 0.7,
    max_flagged_claims: int | None = None,
    min_regression_pass_rate: float | None = None,
    max_avg_latency_ms_per_step: float | None = None,
    max_avg_cost_per_trace_usd: float | None = None,
    min_judged_output_steps: int = 1,
) -> dict:
    """Evaluate the gate. ``traces`` must be newest first."""
    needle = (agent_name or "").strip().lower()
    scoped = [
        t for t in traces if not needle or needle in t.agent_name.lower()
    ]
    if last_n_traces is not None:
        scoped = scoped[:last_n_traces]

    steps = [s for t in scoped for s in t.steps]
    judged = [
        s for s in steps
        if s.judge_result and s.judge_result.passed is not None
    ]
    flagged_steps = [s for s in judged if s.judge_result.passed is False]
    flagged_claims = sum(
        len(s.judge_result.flagged_claims) for s in flagged_steps
    )
    pass_rate = (
        round((len(judged) - len(flagged_steps)) / len(judged), 3)
        if judged else None
    )
    groundedness_values = [
        s.judge_result.groundedness_score for s in judged
        if s.judge_result.groundedness_score is not None
    ]
    avg_groundedness = (
        round(sum(groundedness_values) / len(groundedness_values), 3)
        if groundedness_values else None
    )
    avg_latency = (
        round(sum(s.latency_ms for s in steps) / len(steps), 1)
        if steps else None
    )
    avg_cost = (
        round(sum(s.cost for s in steps) / len(scoped), 6)
        if scoped else None
    )
    # Regression runs are attributed through their test's agent in the
    # comparison view; here the run records carry no agent name, so a
    # regression check is over all recorded runs (stated in detail).
    regression_pass_rate = (
        round(
            sum(1 for r in regression_runs if r.passed)
            / len(regression_runs),
            3,
        )
        if regression_runs else None
    )

    checks: list[dict] = []

    def _min_check(name, threshold, actual, unit_detail):
        if threshold is None:
            return
        if actual is None:
            checks.append(_check(
                name, threshold, None, None,
                f"no data to evaluate {unit_detail}",
            ))
        else:
            checks.append(_check(
                name, threshold, actual, actual >= threshold,
                f"{unit_detail} must be at least {threshold}",
            ))

    def _max_check(name, threshold, actual, unit_detail):
        if threshold is None:
            return
        if actual is None:
            checks.append(_check(
                name, threshold, None, None,
                f"no data to evaluate {unit_detail}",
            ))
        else:
            checks.append(_check(
                name, threshold, actual, actual <= threshold,
                f"{unit_detail} must be at most {threshold}",
            ))

    # Sample size first: a 100% pass rate over one step proves little,
    # so the caller can demand a minimum judged sample. Below it the
    # gate is insufficient_data even if every rate looks perfect.
    checks.append(_check(
        "min_judged_output_steps",
        min_judged_output_steps,
        len(judged),
        len(judged) >= min_judged_output_steps or None,
        "judged output steps in scope; below this the sample is too "
        "small to pass a gate",
    ))
    _min_check("min_pass_rate", min_pass_rate, pass_rate,
               "judged-step pass rate")
    _min_check("min_avg_groundedness", min_avg_groundedness,
               avg_groundedness, "average groundedness")
    _max_check("max_flagged_claims", max_flagged_claims,
               flagged_claims if judged else None,
               "flagged claims in scope")
    _min_check("min_regression_pass_rate", min_regression_pass_rate,
               regression_pass_rate,
               "regression-run pass rate (all recorded runs)")
    _max_check("max_avg_latency_ms_per_step",
               max_avg_latency_ms_per_step, avg_latency,
               "average latency per step, as reported")
    _max_check("max_avg_cost_per_trace_usd",
               max_avg_cost_per_trace_usd, avg_cost,
               "average cost per trace, as reported")

    if any(c["passed"] is False for c in checks):
        status = "failed"
    elif any(c["passed"] is None for c in checks):
        status = "insufficient_data"
    else:
        status = "passed"

    return {
        "status": status,
        "passed": status == "passed",
        "scope": {
            "agent_name": agent_name,
            "last_n_traces": last_n_traces,
            "traces": len(scoped),
            "steps": len(steps),
            "judged_output_steps": len(judged),
            "flagged_steps": len(flagged_steps),
            "flagged_claims": flagged_claims,
            "pass_rate": pass_rate,
            "avg_groundedness": avg_groundedness,
            "avg_latency_ms_per_step": avg_latency,
            "avg_cost_per_trace_usd": avg_cost,
            "regression_runs": len(regression_runs),
            "regression_pass_rate": regression_pass_rate,
        },
        "checks": checks,
        "note": (
            "A check with passed=null could not be evaluated (no data); "
            "the gate never passes on missing data. Latency/cost are "
            "as reported by the agent."
        ),
    }
