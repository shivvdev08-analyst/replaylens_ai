"""Quality drift: is the agent getting worse, or is it just noise?

The trend view shows pass rate per day; this answers the decision
question after a prompt/model change -- compare the most recent
``window_days`` against the equal-length window before it. A drop from
95% to 90% on twenty judged steps is noise; the same drop on two
thousand is a regression. So alongside the raw deltas (pass rate,
groundedness, flagged claims per judged step, latency/cost per trace
as reported, failure-kind shifts) the pass-rate change carries a
two-proportion z-test p-value, and the verdict refuses to call a
change real unless it is both material (>= 5 points) and significant
(p < 0.05):

- ``regressed`` / ``improved``: material and significant;
- ``watch``: material but not significant yet -- keep collecting;
- ``stable``: no material move;
- ``insufficient_data``: either window has fewer than ``min_judged``
  judged output steps. Absence of data is never "stable".

Honest scope: windows split on trace ``created_at`` (judging time is
not recorded, so a trace counts in the window it ran, with its current
verdict -- same convention as the trend view). The z-test assumes
judged steps are independent; repeated identical inputs (see
flakiness) weaken that. Latency/cost are as reported by the agent.
"""
from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timedelta, timezone

from .models import StepType

MATERIAL_DELTA = 0.05


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _window_stats(traces) -> dict:
    judged = [
        s for t in traces for s in t.steps
        if s.type == StepType.output and s.judge_result
        and s.judge_result.passed is not None
    ]
    passed = sum(1 for s in judged if s.judge_result.passed)
    scores = [s.judge_result.groundedness_score for s in judged
              if s.judge_result.groundedness_score is not None]
    kinds = Counter(
        c.kind for s in judged for c in s.judge_result.flagged_claims)
    flagged_claims = sum(kinds.values())
    with_steps = [t for t in traces if t.steps]
    latencies = [sum(s.latency_ms for s in t.steps) for t in with_steps]
    costs = [sum(s.cost for s in t.steps) for t in with_steps]
    return {
        "traces": len(traces),
        "judged_output_steps": len(judged),
        "passed_steps": passed,
        "flagged_steps": len(judged) - passed,
        "pass_rate": round(passed / len(judged), 3) if judged else None,
        "avg_groundedness": (
            round(sum(scores) / len(scores), 3) if scores else None),
        "flagged_claims": flagged_claims,
        "flagged_claims_per_judged_step": (
            round(flagged_claims / len(judged), 3) if judged else None),
        "avg_latency_ms_per_trace": (
            round(sum(latencies) / len(latencies), 1) if latencies else None),
        "avg_cost_per_trace_usd": (
            round(sum(costs) / len(costs), 6) if costs else None),
        "failure_kinds": dict(sorted(kinds.items())),
    }


def _delta(current, previous, digits=3):
    if current is None or previous is None:
        return None
    return round(current - previous, digits)


def _pct_change(current, previous):
    if current is None or previous is None or previous == 0:
        return None
    return round((current - previous) / previous * 100, 1)


def _two_proportion_p_value(passed_a, n_a, passed_b, n_b):
    """Two-sided p-value for pass-rate difference (normal approx.)."""
    if not n_a or not n_b:
        return None
    pooled = (passed_a + passed_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se == 0:
        # Both windows at the same extreme (all pass or all fail).
        return 1.0
    z = (passed_b / n_b - passed_a / n_a) / se
    return round(math.erfc(abs(z) / math.sqrt(2)), 4)


def quality_drift(traces, window_days: int = 7,
                  agent_name: str | None = None, tag: str | None = None,
                  min_judged: int = 5,
                  now: datetime | None = None) -> dict:
    """Current window vs the previous equal-length window.

    ``agent_name`` is a case-insensitive substring, ``tag`` an exact
    tag match. ``now`` is injectable for tests; traces recorded after
    ``now`` (clock skew / imports) belong to neither window.
    """
    now = _aware(now or datetime.now(timezone.utc))
    window = timedelta(days=window_days)
    current_start = now - window
    previous_start = now - 2 * window
    selected = [
        t for t in traces
        if (agent_name is None
            or agent_name.lower() in t.agent_name.lower())
        and (tag is None or tag in t.tags)
    ]
    current = [t for t in selected
               if current_start < _aware(t.created_at) <= now]
    previous = [t for t in selected
                if previous_start < _aware(t.created_at) <= current_start]
    cur = _window_stats(current)
    prev = _window_stats(previous)

    pass_delta = _delta(cur["pass_rate"], prev["pass_rate"])
    p_value = _two_proportion_p_value(
        prev["passed_steps"], prev["judged_output_steps"],
        cur["passed_steps"], cur["judged_output_steps"])
    significant = p_value is not None and p_value < 0.05
    if (cur["judged_output_steps"] < min_judged
            or prev["judged_output_steps"] < min_judged):
        verdict = "insufficient_data"
    elif pass_delta is not None and abs(pass_delta) >= MATERIAL_DELTA:
        if not significant:
            verdict = "watch"
        else:
            verdict = "regressed" if pass_delta < 0 else "improved"
    else:
        verdict = "stable"

    kind_names = set(cur["failure_kinds"]) | set(prev["failure_kinds"])
    shifts = sorted(
        ({
            "kind": kind,
            "previous": prev["failure_kinds"].get(kind, 0),
            "current": cur["failure_kinds"].get(kind, 0),
            "delta": (cur["failure_kinds"].get(kind, 0)
                      - prev["failure_kinds"].get(kind, 0)),
        } for kind in kind_names),
        key=lambda r: (-abs(r["delta"]), r["kind"]),
    )[:5]

    return {
        "window_days": window_days,
        "min_judged": min_judged,
        "current_window": {
            "start": current_start.isoformat(), "end": now.isoformat(),
            **cur,
        },
        "previous_window": {
            "start": previous_start.isoformat(),
            "end": current_start.isoformat(), **prev,
        },
        "deltas": {
            "pass_rate": pass_delta,
            "avg_groundedness": _delta(
                cur["avg_groundedness"], prev["avg_groundedness"]),
            "flagged_claims_per_judged_step": _delta(
                cur["flagged_claims_per_judged_step"],
                prev["flagged_claims_per_judged_step"]),
            "avg_latency_ms_per_trace": _delta(
                cur["avg_latency_ms_per_trace"],
                prev["avg_latency_ms_per_trace"], digits=1),
            "avg_latency_pct_change": _pct_change(
                cur["avg_latency_ms_per_trace"],
                prev["avg_latency_ms_per_trace"]),
            "avg_cost_per_trace_usd": _delta(
                cur["avg_cost_per_trace_usd"],
                prev["avg_cost_per_trace_usd"], digits=6),
            "avg_cost_pct_change": _pct_change(
                cur["avg_cost_per_trace_usd"],
                prev["avg_cost_per_trace_usd"]),
        },
        "pass_rate_p_value": p_value,
        "pass_rate_significant": significant,
        "verdict": verdict,
        "failure_kind_shifts": shifts,
        "note": (
            "Windows split on trace created_at (UTC) with current judge "
            "verdicts; judging time is not recorded. Verdict needs a "
            ">=5-point pass-rate move at p<0.05 (two-proportion z-test, "
            "judged steps assumed independent) and at least min_judged "
            "judged steps per window, otherwise watch/insufficient_data. "
            "Latency/cost are as reported by the agent."
        ),
    }
