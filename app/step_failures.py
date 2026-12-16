"""Tool/retrieval failure audit: work steps that failed mid-run.

The judge checks the final answer against its evidence. It cannot see
that the tool call before it timed out, retrieval returned nothing, or
an API returned HTTP 503 -- and if the agent then answers confidently
from memory, the answer can even pass judging while the run's actual
data path was broken. Conversely a failure the agent recovered from
(retry succeeded, then answered) is healthy behaviour worth telling
apart from silently answering anyway.

This audit scans tool and retrieval steps for strong failure markers
and classifies what happened next in the same trace:

- ``recovered_retry`` -- a later step of the same type recorded no
  failure before the answer (or trace end).
- ``answered_after_failure`` -- an output step follows with no
  successful same-type retry: the suspicious case, especially when
  that answer still passed judging.
- ``no_output_after_failure`` -- the run produced no answer after the
  failure (crashed/abandoned, or failure was the last thing recorded).

Failure kinds: ``timeout``, ``http_error`` (429/5xx status mentions),
``exception`` (traceback / XxxError: / exception), ``explicit_failure``
("step failed", "failed to", "error:"), ``empty_retrieval`` (retrieval
step with no evidence chunks and empty/no-results content).

Honest scope: lexical markers on recorded content, a review queue not
a verdict. A tool step *discussing* an error (log analysis) can match;
a failure recorded only as a status field the agent never wrote into
content is invisible. Recovery means a later same-type step without
markers -- it does not prove the retry returned the right data. The
failure rate is null when no tool/retrieval steps were recorded.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
FAILURE_KINDS = ("timeout", "http_error", "exception",
                 "explicit_failure", "empty_retrieval")
_WORK_TYPES = (StepType.tool, StepType.retrieval)

_PATTERNS = (
    ("timeout", r"\btimed?\s?out\b|\btimeout\b|\bdeadline exceeded\b"),
    ("http_error", r"\bhttp(?:/\d(?:\.\d)?)?\s*(?:429|5\d\d)\b"
                   r"|\bstatus(?:\s*code)?[:= ]\s*(?:429|5\d\d)\b"
                   r"|\b(?:429|5\d\d)\s+(?:too many requests|internal server"
                   r" error|bad gateway|service unavailable|gateway timeout)\b"),
    ("exception", r"traceback \(most recent call last\)"
                  r"|\b[A-Z][A-Za-z]*Error\s*:|\bexception\b"
                  r"|\bconnection (?:refused|reset|error)\b"
                  r"|\bpermission denied\b"),
    ("explicit_failure", r"\bstep failed\b|\bfailed to\b|\bfailure\b"
                         r"|\berror\s*:|\bunsuccessful\b"),
)
_COMPILED = tuple((kind, re.compile(p, re.IGNORECASE))
                  for kind, p in _PATTERNS)
_EMPTY_RETRIEVAL_RE = re.compile(
    r"^\s*$|\bno (?:results?|documents?|matches|chunks?)\b"
    r"|\b0 (?:results?|documents?|matches)\b|\bempty\b", re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join((text or "").split())
    return text[:_PREVIEW_CHARS].rstrip() + "…" \
        if len(text) > _PREVIEW_CHARS else text


def _step_failures(step) -> list[dict]:
    content = step.content or ""
    found = []
    for kind, pattern in _COMPILED:
        match = pattern.search(content)
        if match:
            found.append({"kind": kind,
                          "detail": f"{kind}: {match.group(0)!r}"})
    if step.type == StepType.retrieval and not step.evidence_chunks \
            and _EMPTY_RETRIEVAL_RE.search(content):
        found.append({"kind": "empty_retrieval",
                      "detail": "retrieval returned no evidence chunks"})
    return found


def step_failures(traces, *, agent_name: str | None = None,
                  tag: str | None = None, limit: int = 10) -> dict:
    """Audit tool/retrieval steps for failures and what happened next."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    by_kind = {kind: 0 for kind in FAILURE_KINDS}
    outcomes = {"recovered_retry": 0, "answered_after_failure": 0,
                "no_output_after_failure": 0}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_failed": 0, "failures": 0,
            "answered_after_failure": 0,
        })
        failures_by_index = {}
        for index, step in enumerate(trace.steps):
            if step.type not in _WORK_TYPES:
                continue
            steps_checked += 1
            agent["steps_checked"] += 1
            found = _step_failures(step)
            if found:
                failures_by_index[index] = found
        for index, found in failures_by_index.items():
            step = trace.steps[index]
            agent["steps_failed"] += 1
            agent["failures"] += len(found)
            traces_affected.add(trace.id)
            for item in found:
                by_kind[item["kind"]] += 1
            later = trace.steps[index + 1:]
            recovered = any(
                s.type == step.type and (index + 1 + i) not in failures_by_index
                for i, s in enumerate(later))
            outputs = [s for s in later if s.type == StepType.output]
            if recovered:
                outcome = "recovered_retry"
            elif outputs:
                outcome = "answered_after_failure"
                agent["answered_after_failure"] += 1
            else:
                outcome = "no_output_after_failure"
            outcomes[outcome] += 1
            worst.append({
                "trace_id": trace.id, "step_id": step.id,
                "agent_name": trace.agent_name,
                "input_preview": _preview(trace.input),
                "step_type": step.type.value,
                "position": index + 1,
                "content_preview": _preview(step.content),
                "failure_count": len(found),
                "kinds": sorted({f["kind"] for f in found}),
                "outcome": outcome,
                # Passed judging after a broken data path is the point.
                "answer_judge_passed": (
                    outputs[-1].judge_result.passed
                    if outputs and outputs[-1].judge_result else None),
                "examples": found,
            })

    steps_failed = sum(a["steps_failed"] for a in per_agent.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["steps_checked"]
        by_agent.append({**agent, "failure_rate": (
            round(agent["steps_failed"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["failure_rate"] is None,
                                 -(a["failure_rate"] or 0),
                                 -a["failures"], a["agent_name"]))
    # Unrecovered answers first: those reached a user.
    rank = {"answered_after_failure": 0, "no_output_after_failure": 1,
            "recovered_retry": 2}
    worst.sort(key=lambda w: (rank[w["outcome"]], -w["failure_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_work_steps"
    elif steps_failed:
        verdict = "failures_found"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_failures": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_failed": steps_failed,
        "failure_rate": (round(steps_failed / steps_checked, 3)
                         if steps_checked else None),
        "total_failures": sum(by_kind.values()),
        "by_kind": by_kind,
        "outcomes": outcomes,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Only tool/retrieval steps are scanned, for lexical failure "
            "markers in recorded content. The judge checks the answer "
            "against evidence and cannot see a broken data path before "
            "it; answered_after_failure with answer_judge_passed=true "
            "means the agent answered (and passed) despite a failed "
            "tool/retrieval step and no successful retry. Recovery is "
            "a later same-type step without markers, not proof the "
            "retry returned correct data. A step discussing an error "
            "can match lexically -- review queue, not verdict. Rate "
            "is null when no tool/retrieval steps were recorded."),
    }
