"""Sequences audit: grounded numbers, wrong AP/GP maths.

The judge checks whether an answer's numbers appear in the
evidence. It never applies a sequence formula. So for an
arithmetic progression with first term 2 and common
difference 3, "the 10th term is 32" passes judging whenever
those numbers are grounded -- even though the 10th term is
2 + 9*3 = 29, not 2 + 10*3. The off-by-one (n instead of
n-1 steps from the first term) is the classic sequence
error, in arithmetic and geometric progressions alike.

This audit extracts stated claims from output steps and
recomputes them:

- ``wrong_nth_term`` -- nth term of an arithmetic
  progression (a + (n-1)d) or geometric progression
  (a * r^(n-1)), from stated first term + common
  difference/ratio, or from a listed sequence
  ("2, 5, 8, ..." / "3, 6, 12, ...").
- ``wrong_series_sum`` -- sum of the first n terms
  (AP: n/2 * (2a + (n-1)d); GP: a(r^n - 1)/(r - 1), or
  n*a when r = 1), and the sum to infinity of a GP
  (a / (1 - r)).
- ``undefined_infinite_sum`` -- a sum to infinity claimed
  for a GP with |r| >= 1 (and a != 0), which diverges.
- ``invalid_term_index`` -- a 0th (or negative) term, or a
  sum of the first 0 terms: terms are counted from 1.

Rounding to the decimal places stated is honoured; an
explicitly approximate claim ("about 29") gets a 5%
tolerance. Correct claims are counted too, so the error
rate has a denominator: an agent that never states a
checkable claim has none checked, not a perfect score
(``sequence_error_rate`` is null then).

Honest scope: only explicit forms stating the progression
kind (or a list that is unambiguously arithmetic or
geometric), its parameters, and the claimed term/sum in
one sentence are recomputed. Harmonic progressions,
recurrences, spelled-out numbers, and term indices above
1000 are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
SEQUENCE_KINDS = ("wrong_nth_term", "wrong_series_sum",
                  "undefined_infinite_sum", "invalid_term_index")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)"
_MAX_N = 1000

_NTH_RE = re.compile(
    rf"\b(?:the\s+)?(?P<n>\d+)(?:st|nd|rd|th)\s+term\s*"
    rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})",
    re.IGNORECASE)
_SUM_N_RE = re.compile(
    rf"\bsum\s+of\s+(?:the\s+)?first\s+(?P<n>\d+)\s+terms?\s*"
    rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})",
    re.IGNORECASE)
_SUM_INF_RE = re.compile(
    rf"\b(?:sum\s+to\s+infinity|infinite\s+sum|"
    rf"sum\s+of\s+the\s+infinite\s+"
    rf"(?:series|progression|sequence))\s*"
    rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})",
    re.IGNORECASE)
_LIST_RE = re.compile(
    rf"(?P<items>{_NUM}(?:\s*,\s*{_NUM}){{2,}})\s*"
    rf"(?:,?\s*(?:\.\.\.|…))")


def _param(sentence: str, labels: str):
    match = re.search(
        rf"\b(?:{labels})\s*(?:=|is|equals?|of|:)?\s*({_NUM})",
        sentence, re.IGNORECASE)
    return float(match.group(1).replace(",", "")) if match else None


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e18:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _matches(raw: str, claimed: float, expected: float,
             approx: bool) -> bool:
    if approx:
        tolerance = max(abs(expected) * 0.05, 0.01)
    elif "." in raw:
        places = len(raw.split(".", 1)[1].strip())
        tolerance = 0.5 * 10 ** -places + 1e-12
    else:
        tolerance = 0.5 + 1e-12
    return abs(claimed - expected) <= tolerance


def _check(claim, kind, label, expected, raw, approx):
    claimed = float(raw.replace(",", ""))
    if _matches(raw, claimed, expected, approx):
        return {"kind": None, "claim": claim}
    return {"kind": kind, "claim": claim,
            "detail": f"{label} is {_fmt(expected)}, "
                      f"not {_fmt(claimed)}"}


def _progression(sentence: str):
    """(kind, a, step) -- kind 'arithmetic'/'geometric'."""
    lower = sentence.lower()
    a = _param(sentence, r"first\s+term")
    if "arithmetic" in lower:
        d = _param(sentence, r"common\s+difference")
        if a is not None and d is not None:
            return "arithmetic", a, d
    if "geometric" in lower:
        r = _param(sentence, r"common\s+ratio")
        if a is not None and r is not None:
            return "geometric", a, r
    # Listed sequence: infer only when unambiguous.
    match = _LIST_RE.search(sentence)
    if match:
        items = [float(x) for x in
                 match.group("items").split(",") if x.strip()]
        diffs = [items[i + 1] - items[i]
                 for i in range(len(items) - 1)]
        if all(abs(d - diffs[0]) < 1e-12 for d in diffs):
            # A constant list is both AP and GP; either
            # formula gives the same term/sum, AP is fine.
            return "arithmetic", items[0], diffs[0]
        if all(x != 0 for x in items):
            ratios = [items[i + 1] / items[i]
                      for i in range(len(items) - 1)]
            if all(abs(r - ratios[0]) < 1e-12 for r in ratios):
                return "geometric", items[0], ratios[0]
    return None


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    prog = _progression(sentence)
    if prog is None:
        return []
    kind, a, step = prog
    name = ("arithmetic progression" if kind == "arithmetic"
            else "geometric progression")
    param = (f"first term {_fmt(a)}, common "
             f"{'difference' if kind == 'arithmetic' else 'ratio'} "
             f"{_fmt(step)}")
    results: list[dict] = []

    for match in _NTH_RE.finditer(sentence):
        n = int(match.group("n"))
        raw, approx = match.group("claimed"), bool(match.group("approx"))
        if n < 1:
            results.append({
                "kind": "invalid_term_index", "claim": claim,
                "detail": f"terms are counted from 1, so there "
                          f"is no {n}th term"})
            continue
        if n > _MAX_N:
            continue
        try:
            expected = (a + (n - 1) * step if kind == "arithmetic"
                        else a * step ** (n - 1))
        except OverflowError:
            continue
        results.append(_check(
            claim, "wrong_nth_term",
            f"the {n}th term of the {name} ({param})",
            expected, raw, approx))

    for match in _SUM_N_RE.finditer(sentence):
        n = int(match.group("n"))
        raw, approx = match.group("claimed"), bool(match.group("approx"))
        if n < 1:
            results.append({
                "kind": "invalid_term_index", "claim": claim,
                "detail": "a sum of the first 0 terms is not "
                          "a series sum; terms are counted from 1"})
            continue
        if n > _MAX_N:
            continue
        try:
            if kind == "arithmetic":
                expected = n / 2 * (2 * a + (n - 1) * step)
            elif step == 1:
                expected = n * a
            else:
                expected = a * (step ** n - 1) / (step - 1)
        except OverflowError:
            continue
        results.append(_check(
            claim, "wrong_series_sum",
            f"the sum of the first {n} terms of the {name} "
            f"({param})", expected, raw, approx))

    for match in _SUM_INF_RE.finditer(sentence):
        if kind != "geometric":
            continue  # AP infinite sum only if a=d=0; not parsed
        raw, approx = match.group("claimed"), bool(match.group("approx"))
        if abs(step) >= 1 and a != 0:
            results.append({
                "kind": "undefined_infinite_sum", "claim": claim,
                "detail": f"the sum to infinity is undefined "
                          f"(diverges) when |common ratio| >= 1, "
                          f"here r = {_fmt(step)}, not "
                          f"{_fmt(float(raw.replace(',', '')))}"})
            continue
        expected = 0.0 if a == 0 else a / (1 - step)
        results.append(_check(
            claim, "wrong_series_sum",
            f"the sum to infinity of the {name} ({param})",
            expected, raw, approx))
    return results


def extract_sequences(content: str) -> list[dict]:
    """Stated AP/GP claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step sequence issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_sequences(step.content)
        results.append({
            "step": step,
            "sequence_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def sequences(traces, *, agent_name: str | None = None,
              tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated AP/GP claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in SEQUENCE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "sequence_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["sequence_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["sequence_claims_checked"]
                agent["sequence_claims_checked"] += result[
                    "sequence_claims_checked"]
            if not result["issues"]:
                continue
            agent["steps_with_errors"] += 1
            agent["errors"] += len(result["issues"])
            traces_affected.add(trace.id)
            for issue in result["issues"]:
                by_kind[issue["kind"]] += 1
            worst.append({
                "trace_id": trace.id, "step_id": step.id,
                "agent_name": trace.agent_name,
                "input_preview": _preview(trace.input),
                "output_preview": _preview(step.content),
                "evidence_chunks": len(step.evidence_chunks),
                "sequence_claims_checked": result[
                    "sequence_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with a wrong term is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["sequence_claims_checked"]
        by_agent.append({**agent, "sequence_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["sequence_error_rate"] is None,
        -(a["sequence_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_sequence_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_sequence_claims": steps_with_claims,
        "sequence_claims_checked": claims_checked,
        "sequence_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "sequence_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated arithmetic/geometric progression claims in "
            "output steps are recomputed: for first term 2 and "
            "common difference 3, the 10th term is 2 + 9*3 = "
            "29, not 32 -- the first term needs n-1 steps to "
            "reach term n, not n. The judge checks that numbers "
            "appear in evidence, never applies a sequence "
            "formula, so a wrong term or series sum passes "
            "judging whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. A GP sum to infinity exists only when "
            "|common ratio| < 1. Rounding to the stated "
            "decimal places is honoured. Correct claims are "
            "counted, so the rate is null -- not zero -- when "
            "none was stated. Harmonic progressions, "
            "recurrences and spelled-out numbers are not "
            "parsed."),
    }
