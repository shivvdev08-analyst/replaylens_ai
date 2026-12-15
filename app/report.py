"""Markdown incident report for one trace (v1.30.0).

JSON export is for re-importing into another ReplayLens and OTLP export
is for observability backends; neither is what you paste into a GitHub
issue or a Slack thread when an agent gives a wrong answer. This renders
one trace as a self-contained Markdown report a human can read without
ReplayLens running: verdict summary first (what failed and why), then
the step-by-step replay with evidence, then regression coverage.

Honest scope: the report shows stored text exactly as recorded (so
ingestion redaction applies), latency/cost are as reported by the agent,
and an unjudged trace says so instead of implying a verdict. Content is
fenced with a backtick run longer than any inside it, so step text
containing ``` cannot break out of its code block and forge report
sections.
"""
from __future__ import annotations

import re

from .models import RegressionTest, Trace

_BACKTICKS = re.compile(r"`+")


def _fence(text: str) -> str:
    longest = max((len(m.group()) for m in _BACKTICKS.finditer(text)),
                  default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text}\n{fence}"


def _inline(text: str) -> str:
    """One-line cell text: pipes/newlines cannot break the table."""
    return " ".join(text.split()).replace("|", "\\|")


def _score(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def build_trace_report(trace: Trace,
                       regression_tests: list[RegressionTest]) -> str:
    """Render ``trace`` (+ regression tests derived from it) as Markdown."""
    judged = [s for s in trace.steps
              if s.judge_result is not None
              and s.judge_result.passed is not None]
    flagged = [(s, c) for s in judged
               for c in s.judge_result.flagged_claims]
    total_latency = sum(s.latency_ms for s in trace.steps)
    total_cost = sum(s.cost for s in trace.steps)
    own_tests = [t for t in regression_tests if t.trace_id == trace.id]

    if not judged:
        verdict = "not judged yet — no verdict to report"
    elif flagged:
        verdict = (f"FLAGGED — {len(flagged)} unsupported claim(s) in "
                   f"{len({s.id for s, _ in flagged})} output step(s)")
    else:
        verdict = f"passed — {len(judged)} output step(s) judged clean"

    lines = [
        f"# ReplayLens incident report — {trace.agent_name}",
        "",
        f"- **Trace:** `{trace.id}`",
        f"- **Status:** {trace.status}",
        f"- **Verdict:** {verdict}",
        f"- **Recorded:** {trace.created_at.isoformat()}",
        f"- **Tags:** {', '.join(trace.tags) if trace.tags else '(none)'}",
        f"- **Steps:** {len(trace.steps)} · "
        f"**Latency (as reported):** {total_latency:.0f} ms · "
        f"**Cost (as reported):** ${total_cost:.4f}",
        "",
        "## Input",
        "",
        _fence(trace.input),
        "",
    ]

    if flagged:
        lines += ["## Flagged claims", "",
                  "| Kind | Claim | Why it was flagged | Overlap |",
                  "|---|---|---|---|"]
        for _step, claim in flagged:
            lines.append(
                f"| `{claim.kind}` | {_inline(claim.claim)} | "
                f"{_inline(claim.reason)} | {claim.overlap:.3f} |")
        lines.append("")

    lines += ["## Replay", ""]
    if not trace.steps:
        lines += ["(no steps recorded)", ""]
    for i, step in enumerate(trace.steps, 1):
        lines.append(
            f"### {i}. {step.type.value} — {step.latency_ms:.0f} ms · "
            f"${step.cost:.4f}")
        lines += ["", _fence(step.content), ""]
        if step.evidence_chunks:
            lines.append("Evidence:")
            lines.append("")
            for chunk in step.evidence_chunks:
                lines += [_fence(chunk), ""]
        result = step.judge_result
        if result is not None and result.passed is not None:
            lines.append(
                f"Judge (`{result.judge}`): "
                f"{'passed' if result.passed else 'FLAGGED'} · "
                f"groundedness {_score(result.groundedness_score)} · "
                f"relevance {_score(result.relevance_score)} · "
                f"instruction-following "
                f"{_score(result.instruction_following_score)}")
            lines.append("")
            if result.human_feedback is not None:
                note = result.human_feedback.note
                lines.append(
                    f"Human feedback: {result.human_feedback.verdict}"
                    + (f" — {_inline(note)}" if note else ""))
                lines.append("")

    lines += ["## Regression coverage", ""]
    if own_tests:
        for test in own_tests:
            lines.append(
                f"- `{test.id}` — {len(test.flagged_claims)} flagged "
                f"claim(s) captured; expected: "
                f"{_inline(test.expected_behavior)}")
    elif flagged:
        lines.append(
            "No regression test yet — convert this trace so the failure "
            "stays fixed (`POST /traces/{id}/regression-test`).")
    else:
        lines.append("No regression test derived from this trace.")
    lines += [
        "",
        "---",
        "Generated by ReplayLens AI from stored trace data; latency/cost "
        "are as reported by the agent, and stored text went through "
        "ingestion redaction.",
        "",
    ]
    return "\n".join(lines)
