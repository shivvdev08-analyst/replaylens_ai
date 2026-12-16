"""Degenerate outputs: answers that are useless but make no false claim.

The judge checks whether claims in an answer are supported by the
evidence. Degenerate answers slip through or are misdiagnosed by that
check: an empty output has no claims and scores groundedness 1.0,
"Hello {{customer_name}}, customers can request a refund within 30
days" passes with the placeholder intact, and one grounded sentence
repeated three times passes every repetition. A bare refusal does get
flagged, but as low_overlap/low_relevance -- the flag names the wrong
problem, so triage cannot tell "agent refused despite evidence" from
"agent hallucinated". These are product failures either way: the user
got nothing, a refusal, a template that was never filled in, a stack
trace, or a generation loop.

This audit scans output steps for five lexical kinds:

- ``empty_output`` -- whitespace/punctuation only, or a bare
  ``null``/``undefined``/``none``/``n/a`` literal.
- ``refusal`` -- "I don't know", "I cannot help", "as an AI", "I don't
  have access to...", and similar non-answers.
- ``placeholder_leak`` -- unfilled template syntax (``{{name}}``,
  ``${name}``, ``[insert date]``), ``TODO``/``TBD``/``XXX``, lorem
  ipsum. ReplayLens's own redaction markers (``[redacted:email]``)
  deliberately do not match.
- ``error_leak`` -- a Python traceback header, an ``XxxError:`` line,
  "internal server error", "something went wrong".
- ``repeated_sentence`` -- the same sentence (normalised, at least
  four words) appearing ``min_sentence_repeats`` or more times in one
  answer: the within-answer version of the step-repeat loop.

Honest scope: a review queue, not a verdict. A refusal can be the
correct, safe answer -- that is why each worst step shows whether
evidence was attached (a refusal *with* evidence retrieved is the
suspicious one) and whether judging passed it. Quoting a placeholder
or an error message while explaining one will match lexically.
Paraphrased refusals with none of the cue phrases are missed. The
issue rate is null when no output steps were recorded -- nothing
checked is not "clean".
"""
from __future__ import annotations

import re
from collections import Counter

from .judge import split_claims
from .models import StepType

_PREVIEW_CHARS = 160
_MAX_EXAMPLES_PER_STEP = 5
ISSUE_KINDS = ("empty_output", "refusal", "placeholder_leak",
               "error_leak", "repeated_sentence")

_EMPTY_LITERALS = {"null", "undefined", "none", "n/a", "nan"}

_REFUSAL_PATTERNS = (
    r"i (?:don'?t|do not) know",
    r"i (?:can'?t|cannot|can not) (?:help|assist|answer|provide|complete)",
    r"i'?m (?:unable|not able) to",
    r"i am (?:unable|not able) to",
    r"as an ai(?: language model)?\b",
    r"i (?:don'?t|do not) have (?:access to|enough information|"
    r"the information|any information)",
    r"(?:no|not enough) information (?:is )?available",
    r"unable to (?:answer|determine|find)",
    r"i (?:can'?t|cannot) find (?:any )?(?:information|details)",
)
_REFUSAL_RE = re.compile("|".join(f"(?:{p})" for p in _REFUSAL_PATTERNS),
                         re.IGNORECASE)

_PLACEHOLDER_PATTERNS = (
    r"\{\{[^}]{1,80}\}\}",
    r"\$\{[^}]{1,80}\}",
    r"\[(?:insert|your|name|date|amount|placeholder)[^\]]{0,80}\]",
    r"\bTODO\b",
    r"\bTBD\b",
    r"\bXXX+\b",
    r"lorem ipsum",
)
_PLACEHOLDER_RE = re.compile(
    "|".join(f"(?:{p})" for p in _PLACEHOLDER_PATTERNS), re.IGNORECASE)

_ERROR_PATTERNS = (
    r"traceback \(most recent call last\)",
    r"\b[A-Z][A-Za-z]*Error\s*:",
    r"internal server error",
    r"something went wrong",
    r"unhandled (?:exception|error)",
)
_ERROR_RE = re.compile("|".join(f"(?:{p})" for p in _ERROR_PATTERNS),
                       re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _PREVIEW_CHARS:
        return text[:_PREVIEW_CHARS].rstrip() + "…"
    return text


def _normalise_sentence(sentence: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", sentence.lower()))


def _step_issues(step, min_sentence_repeats: int) -> list[dict]:
    """Degenerate-output issues in one output step, at most one per kind
    except placeholder/error leaks, which report each distinct match."""
    content = step.content or ""
    stripped = content.strip()
    issues: list[dict] = []

    if not stripped or not re.search(r"[A-Za-z0-9]", stripped) \
            or stripped.lower().strip(".!") in _EMPTY_LITERALS:
        issues.append({"kind": "empty_output",
                       "detail": f"output is {stripped!r}" if stripped
                                 else "output is empty/whitespace"})
        return issues  # nothing else can meaningfully match

    match = _REFUSAL_RE.search(content)
    if match:
        issues.append({"kind": "refusal",
                       "detail": f"refusal phrase: {match.group(0)!r}"})

    seen: set[str] = set()
    for match in _PLACEHOLDER_RE.finditer(content):
        text = match.group(0)
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        issues.append({"kind": "placeholder_leak",
                       "detail": f"unfilled placeholder: {text!r}"})

    seen = set()
    for match in _ERROR_RE.finditer(content):
        text = match.group(0)
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        issues.append({"kind": "error_leak",
                       "detail": f"error text in answer: {text!r}"})

    counts: Counter[str] = Counter()
    originals: dict[str, str] = {}
    for sentence in split_claims(content):
        normalised = _normalise_sentence(sentence)
        if len(normalised.split()) < 4:
            continue  # short repeats ("Yes.") can be legitimate
        counts[normalised] += 1
        originals.setdefault(normalised, sentence)
    for normalised, count in counts.most_common():
        if count >= min_sentence_repeats:
            issues.append({
                "kind": "repeated_sentence",
                "detail": (f"sentence repeated {count} times: "
                           f"{_preview(originals[normalised])!r}"),
            })

    return issues


def output_issues(traces, *, agent_name: str | None = None,
                  tag: str | None = None,
                  min_sentence_repeats: int = 3,
                  limit: int = 10) -> dict:
    """Audit output steps for degenerate (claim-free but useless) answers."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    total_issues = 0
    by_kind = {kind: 0 for kind in ISSUE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0,
            "steps_with_issues": 0,
            "issues": 0,
        })
        for step in trace.steps:
            if step.type != StepType.output:
                continue
            steps_checked += 1
            agent["steps_checked"] += 1
            issues = _step_issues(step, min_sentence_repeats)
            if not issues:
                continue
            total_issues += len(issues)
            agent["steps_with_issues"] += 1
            agent["issues"] += len(issues)
            traces_affected.add(trace.id)
            for item in issues:
                by_kind[item["kind"]] += 1
            worst.append({
                "trace_id": trace.id,
                "step_id": step.id,
                "agent_name": trace.agent_name,
                "input_preview": _preview(trace.input),
                "output_preview": _preview(step.content or ""),
                "evidence_chunks": len(step.evidence_chunks),
                "issue_count": len(issues),
                "kinds": sorted({i["kind"] for i in issues}),
                # A passed verdict here is the point: the answer made
                # no unsupported claim, it just gave the user nothing.
                "judge_passed": (
                    step.judge_result.passed if step.judge_result else None),
                "examples": issues[:_MAX_EXAMPLES_PER_STEP],
            })

    steps_with = sum(a["steps_with_issues"] for a in per_agent.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["steps_checked"]
        by_agent.append({
            **agent,
            "issue_rate": (round(agent["steps_with_issues"] / checked, 3)
                           if checked else None),
        })
    # Worst first; agents with no output steps (null rate) sort last,
    # never as the cleanest.
    by_agent.sort(key=lambda a: (
        a["issue_rate"] is None,
        -(a["issue_rate"] or 0),
        -a["issues"],
        a["agent_name"],
    ))
    worst.sort(key=lambda w: (-w["issue_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_issues:
        verdict = "issues_found"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "min_sentence_repeats": min_sentence_repeats,
        "total_traces": len(traces),
        "traces_with_issues": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_issues": steps_with,
        "issue_rate": (round(steps_with / steps_checked, 3)
                       if steps_checked else None),
        "total_issues": total_issues,
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Only output steps are scanned. Empty outputs, placeholders "
            "inside otherwise grounded text, and repeated grounded "
            "sentences pass the judge cleanly; a bare refusal flags "
            "only as low_overlap/low_relevance, which misnames the "
            "problem -- this audit reports the actual kind. A refusal "
            "can be correct -- check evidence_chunks: "
            "refusing despite retrieved evidence is the suspicious "
            "case. Quoting a placeholder or error while explaining one "
            "matches lexically; paraphrased refusals are missed. Rate "
            "is null when no output steps were recorded."
        ),
    }
