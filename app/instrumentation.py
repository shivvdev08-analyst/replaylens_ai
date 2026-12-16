"""Instrumentation coverage: can the recorded traces be trusted?

Every quality number in ReplayLens is only as good as what agents
recorded. A trace with no output step cannot be judged; an output
with no evidence can only be flagged missing_evidence; an unjudged
backlog makes pass rate describe a biased subset; steps reporting
zero latency/cost make the latency/cost views describe whoever
bothered to report. This audit measures that recording completeness
directly, per check, with example traces for the core gaps, instead
of hiding it inside a composite score.

Honest scope: zero latency/cost can be legitimate (a deterministic
local agent really costs $0), so those checks are labelled
"reported > 0" and never drive the verdict. The verdict only uses
core replay/judge checks: steps, prompt, output, evidence on output
steps, and judged output steps. Rates are null when their
denominator is empty -- no traces is not 100% coverage.
"""
from __future__ import annotations

from collections import defaultdict

from .models import StepType

CORE_KEYS = ("traces_with_steps", "traces_with_prompt",
             "traces_with_output", "output_steps_with_evidence",
             "output_steps_judged")


def _rate(covered: int, total: int):
    return round(covered / total, 3) if total else None


def _check(key, label, covered, total, core=False):
    return {"key": key, "label": label, "covered": covered,
            "total": total, "rate": _rate(covered, total), "core": core}


def _stats(traces) -> list[dict]:
    steps = [s for t in traces for s in t.steps]
    outputs = [s for s in steps if s.type == StepType.output]
    return [
        _check("traces_with_steps", "Traces with any steps",
               sum(1 for t in traces if t.steps), len(traces), True),
        _check("traces_with_prompt", "Traces with a prompt step",
               sum(1 for t in traces
                   if any(s.type == StepType.prompt for s in t.steps)),
               len(traces), True),
        _check("traces_with_output", "Traces with an output step",
               sum(1 for t in traces
                   if any(s.type == StepType.output for s in t.steps)),
               len(traces), True),
        _check("output_steps_with_evidence",
               "Output steps with evidence attached",
               sum(1 for s in outputs
                   if any(c.strip() for c in s.evidence_chunks)),
               len(outputs), True),
        _check("output_steps_judged", "Output steps judged",
               sum(1 for s in outputs if s.judge_result
                   and s.judge_result.passed is not None),
               len(outputs), True),
        _check("steps_with_latency_reported",
               "Steps reporting latency > 0",
               sum(1 for s in steps if s.latency_ms > 0), len(steps)),
        _check("steps_with_cost_reported",
               "Steps reporting cost > 0",
               sum(1 for s in steps if s.cost > 0), len(steps)),
        _check("traces_with_tags", "Traces with tags",
               sum(1 for t in traces if t.tags), len(traces)),
    ]


def _examples(traces, predicate, limit):
    picked = [t for t in traces if predicate(t)]
    picked.sort(key=lambda t: t.created_at, reverse=True)
    return [{"trace_id": t.id, "agent_name": t.agent_name,
             "created_at": t.created_at.isoformat()}
            for t in picked[:limit]]


def instrumentation_coverage(traces, agent_name=None, tag=None,
                             limit: int = 5) -> dict:
    """Recording-completeness audit over recorded traces.

    ``agent_name`` is a case-insensitive substring, ``tag`` an exact
    tag match, ``limit`` caps example traces per gap.
    """
    selected = [
        t for t in traces
        if (agent_name is None
            or agent_name.lower() in t.agent_name.lower())
        and (tag is None or tag in t.tags)
    ]
    checks = _stats(selected)
    if not selected:
        verdict = "no_traces"
    elif any(c["rate"] is not None and c["rate"] < 1
             for c in checks if c["key"] in CORE_KEYS):
        verdict = "gaps_found"
    else:
        verdict = "complete"

    by_agent = defaultdict(list)
    for t in selected:
        by_agent[t.agent_name].append(t)
    agents = []
    for name, agent_traces in by_agent.items():
        agent_checks = {c["key"]: c for c in _stats(agent_traces)}
        agents.append({
            "agent_name": name,
            "traces": len(agent_traces),
            "output_evidence_rate":
                agent_checks["output_steps_with_evidence"]["rate"],
            "judged_rate": agent_checks["output_steps_judged"]["rate"],
            "output_rate": agent_checks["traces_with_output"]["rate"],
        })
    # Worst evidence coverage first; agents with no outputs (null) last,
    # they are already visible in the no-output examples.
    agents.sort(key=lambda a: (
        a["output_evidence_rate"] is None,
        a["output_evidence_rate"] if a["output_evidence_rate"] is not None else 0,
        a["agent_name"]))

    return {
        "traces": len(selected),
        "steps": sum(len(t.steps) for t in selected),
        "output_steps": sum(
            1 for t in selected for s in t.steps
            if s.type == StepType.output),
        "verdict": verdict,
        "checks": checks,
        "gaps": {
            "traces_without_output": _examples(
                selected,
                lambda t: not any(s.type == StepType.output
                                  for s in t.steps), limit),
            "traces_with_unevidenced_output": _examples(
                selected,
                lambda t: any(s.type == StepType.output
                              and not any(c.strip()
                                          for c in s.evidence_chunks)
                              for s in t.steps), limit),
            "traces_with_unjudged_output": _examples(
                selected,
                lambda t: any(s.type == StepType.output
                              and not (s.judge_result
                                       and s.judge_result.passed
                                       is not None)
                              for s in t.steps), limit),
        },
        "agents": agents,
        "note": (
            "Coverage of what agents recorded, not answer quality. "
            "Verdict uses only core checks (steps/prompt/output/"
            "evidence/judged); latency/cost > 0 can legitimately be "
            "zero for local agents, so those rates are informational. "
            "Rates are null when the denominator is empty."
        ),
    }
