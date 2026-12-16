"""Step-sequence integrity: does a trace replay in a believable order?

ReplayLens sells replay: open a trace and read what the agent did, in
order. That only works if the recorded order is coherent. This audit
flags traces whose steps cannot have happened the way they are stored:

- ``output_before_prompt`` -- an answer recorded before the prompt it
  supposedly answers (a prompt exists, just later).
- ``work_after_final_output`` -- prompt/tool/retrieval steps recorded
  after the last output: work done after the final answer was given,
  so either the answer was not final or steps were appended late.
- ``multiple_outputs`` -- more than one output step in a single-input
  trace (streaming partials, a retry that overwrote nothing, or a
  second answer nobody judged as *the* answer).
- ``timestamp_regression`` -- a step timestamped earlier than the step
  before it (beyond a small tolerance): clock skew between services,
  or an import that reordered steps.
- ``step_before_trace`` -- a step timestamped before its own trace
  existed, beyond the same tolerance.

Honest scope: this is a review queue, not a verdict. Multiple outputs
can be legitimate streaming; work after an output can be a deliberate
post-answer logging step. What it cannot be is invisible -- if replay
order is wrong, every "the agent retrieved X then answered Y" story
built on the trace is wrong too. Missing prompts/outputs are *not*
flagged here; that is instrumentation coverage's job. Rates are null
with no traces, never a clean 0% from no data.
"""
from __future__ import annotations

from datetime import timezone

_PREVIEW_CHARS = 120
ISSUE_KINDS = (
    "output_before_prompt",
    "work_after_final_output",
    "multiple_outputs",
    "timestamp_regression",
    "step_before_trace",
)


def _aware(moment):
    """Naive timestamps (hand-imported) are read as UTC, as elsewhere."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _PREVIEW_CHARS:
        return text[:_PREVIEW_CHARS].rstrip() + "…"
    return text


def _trace_issues(trace, tolerance_ms: float) -> dict | None:
    steps = trace.steps
    issues: list[dict] = []

    positions = {}
    for position, step in enumerate(steps, start=1):
        positions.setdefault(step.type.value, []).append(position)

    outputs = positions.get("output", [])
    prompts = positions.get("prompt", [])
    if outputs and prompts and outputs[0] < prompts[0]:
        issues.append({
            "kind": "output_before_prompt",
            "positions": [outputs[0], prompts[0]],
            "detail": (f"first output at step {outputs[0]}, "
                       f"first prompt at step {prompts[0]}"),
        })
    if outputs:
        after = [p for p in range(outputs[-1] + 1, len(steps) + 1)]
        if after:
            kinds = sorted({steps[p - 1].type.value for p in after})
            issues.append({
                "kind": "work_after_final_output",
                "positions": after,
                "detail": (f"{len(after)} non-output step(s) "
                           f"({', '.join(kinds)}) after final output "
                           f"at step {outputs[-1]}"),
            })
    if len(outputs) > 1:
        issues.append({
            "kind": "multiple_outputs",
            "positions": outputs,
            "detail": f"{len(outputs)} output steps in one trace",
        })

    regressions = []
    max_regression_ms = 0.0
    for position in range(2, len(steps) + 1):
        delta_ms = ((_aware(steps[position - 1].created_at)
                     - _aware(steps[position - 2].created_at))
                    .total_seconds() * 1000)
        if delta_ms < -tolerance_ms:
            regressions.append(position)
            max_regression_ms = max(max_regression_ms, -delta_ms)
    if regressions:
        issues.append({
            "kind": "timestamp_regression",
            "positions": regressions,
            "detail": (f"{len(regressions)} step(s) timestamped before "
                       f"the previous step, worst "
                       f"{round(max_regression_ms)} ms earlier"),
        })

    trace_start = _aware(trace.created_at)
    early = [position for position, step in enumerate(steps, start=1)
             if (_aware(step.created_at) - trace_start)
             .total_seconds() * 1000 < -tolerance_ms]
    if early:
        issues.append({
            "kind": "step_before_trace",
            "positions": early,
            "detail": (f"{len(early)} step(s) timestamped before the "
                       f"trace itself was created"),
        })

    if not issues:
        return None
    return {
        "trace_id": trace.id,
        "agent_name": trace.agent_name,
        "input_preview": _preview(trace.input),
        "tags": list(trace.tags),
        "steps": len(steps),
        "issue_count": len(issues),
        "issue_kinds": [issue["kind"] for issue in issues],
        "issues": issues,
    }


def step_sequence(traces, *, agent_name: str | None = None,
                  tag: str | None = None,
                  skew_tolerance_ms: float = 1000,
                  limit: int = 10) -> dict:
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    affected = [row for t in traces
                if (row := _trace_issues(t, skew_tolerance_ms)) is not None]
    affected.sort(key=lambda r: (-r["issue_count"], r["trace_id"]))

    by_kind = {kind: sum(1 for r in affected if kind in r["issue_kinds"])
               for kind in ISSUE_KINDS}

    by_agent = []
    for agent in sorted({t.agent_name for t in traces}):
        agent_traces = [t for t in traces if t.agent_name == agent]
        agent_affected = [r for r in affected
                          if r["agent_name"] == agent]
        by_agent.append({
            "agent_name": agent,
            "traces": len(agent_traces),
            "traces_with_issues": len(agent_affected),
            "issue_rate": round(
                len(agent_affected) / len(agent_traces), 3),
            "issues": sum(r["issue_count"] for r in agent_affected),
        })
    by_agent.sort(key=lambda a: (-a["issue_rate"], -a["issues"],
                                 a["agent_name"]))

    if not traces:
        verdict = "no_traces"
    elif affected:
        verdict = "issues_found"
    else:
        verdict = "clean"
    return {
        "verdict": verdict,
        "skew_tolerance_ms": skew_tolerance_ms,
        "total_traces": len(traces),
        "traces_with_issues": len(affected),
        # Null with no traces: 0% would claim clean replay order
        # from no data at all.
        "issue_rate": (round(len(affected) / len(traces), 3)
                       if traces else None),
        "total_issues": sum(r["issue_count"] for r in affected),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_traces": affected[:limit],
        "note": (
            "Sequence issues are a review queue, not proof the agent "
            "misbehaved: multiple outputs can be streaming partials and "
            "post-output steps can be deliberate logging. Missing "
            "prompts/outputs are instrumentation coverage, not counted "
            "here. Timestamps within the skew tolerance are ignored."
        ),
    }
