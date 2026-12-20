"""Variance audit: grounded numbers, wrong spread maths.

The judge checks whether an answer's numbers appear in the
evidence. It never squares a deviation. So "the population
variance of 2, 4, 4, 4, 5, 5, 7 and 9 is 5" passes judging
whenever those numbers are grounded -- even though the mean
is 5, the squared deviations sum to 32, and 32 / 8 is 4 --
and "the z-score of 70 with mean 50 and standard deviation
10 is 3" passes the same way, even though (70 - 50) / 10
is 2. The aggregate audit recomputes means and medians but
not spread; this audit closes that gap, which matters for
ML answers about feature scaling and outliers.

This audit extracts stated spread claims from output steps
and recomputes them:

- ``wrong_variance`` / ``wrong_standard_deviation`` --
  population (divide by n) and sample (divide by n - 1)
  variance/standard deviation of a stated list, plus the
  variance <-> standard-deviation relation ("variance is
  25, so standard deviation is 4" -- it is 5). An
  unqualified "variance of <list>" is accepted if it
  matches EITHER convention, since textbooks differ on the
  default; only a value matching neither is flagged, and
  the detail names both. Sample variance of a single
  value is undefined (division by n - 1 = 0); population
  variance of a single value is 0.
- ``wrong_z_score`` -- "z-score of 70 with mean 50 and
  standard deviation 10 is 3" (it is 2); a z-score with
  standard deviation 0 is undefined.
- ``impossible_spread`` -- a negative variance or standard
  deviation, which no dataset can produce.

Rounding to the decimal places stated is honoured; an
explicitly approximate claim ("about 4.6") gets a 5%
tolerance. Correct claims are counted too, so the error
rate has a denominator: an agent that never states a
checkable spread claim has none checked, not a perfect
score (``variance_error_rate`` is null then).

Honest scope: only explicit forms stating the list (or
mean/standard deviation for a z-score) and the claimed
value in one sentence are recomputed -- a bare "the
variance is 4" with no list is not counted, except that a
negative one is impossible on its face. Weighted variance,
covariance, correlation and spelled-out numbers are not
parsed.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
VARIANCE_KINDS = ("wrong_variance", "wrong_standard_deviation",
                  "wrong_z_score", "impossible_spread")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_LIST = rf"{_NUM}(?:\s*,\s*{_NUM})*(?:\s*,?\s+and\s+{_NUM})?"
_SPREAD = r"(?:variance|standard\s+deviation|std\.?\s*dev\.?)"
_LIST_RE = re.compile(
    rf"\b(?P<qual>population|sample)?\s*(?P<what>{_SPREAD})\s+of\s+"
    rf"(?:the\s+(?:numbers?|values?|data|scores?|dataset)\s+)?"
    rf"(?P<values>{_LIST})\s*(?:=|is|equals?)\s*"
    rf"(?P<approx>about|around|roughly|approximately)?\s*"
    rf"(?P<claimed>{_NUM})",
    re.IGNORECASE)
_ZSCORE_RE = re.compile(
    rf"\bz[-\s]?score\s+(?:of|for)\s+(?P<value>{_NUM})\s+"
    rf"(?:with\s+)?(?:a\s+)?mean\s+(?:of\s+)?(?P<mean>{_NUM})\s+"
    rf"and\s+(?:a\s+)?(?:standard\s+deviation|std\.?\s*dev\.?)\s+"
    rf"(?:of\s+)?(?P<sd>{_NUM})\s*(?:=|is|equals?)\s*"
    rf"(?P<approx>about|around|roughly|approximately)?\s*"
    rf"(?P<claimed>{_NUM})",
    re.IGNORECASE)
_RELATION_RES = (
    # variance is A ... standard deviation is B
    (re.compile(
        rf"\bvariance\s*(?:=|is)\s*(?P<given>{_NUM})\b[^.]*?"
        rf"\b(?:standard\s+deviation|std\.?\s*dev\.?)\s*"
        rf"(?:=|is)\s*(?P<approx>about|around|roughly|"
        rf"approximately)?\s*(?P<claimed>{_NUM})",
        re.IGNORECASE), "sd"),
    # standard deviation is A ... variance is B
    (re.compile(
        rf"\b(?:standard\s+deviation|std\.?\s*dev\.?)\s*"
        rf"(?:=|is)\s*(?P<given>{_NUM})\b[^.]*?"
        rf"\bvariance\s*(?:=|is)\s*"
        rf"(?P<approx>about|around|roughly|approximately)?\s*"
        rf"(?P<claimed>{_NUM})",
        re.IGNORECASE), "variance"),
)
_NEGATIVE_RE = re.compile(
    rf"\b(?P<what>{_SPREAD})\s*(?:=|is)\s*(?P<claimed>-\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e18:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _num(raw: str) -> float:
    return float(raw.replace(",", ""))


def _matches(raw: str, claimed: float, expected: float,
             approx: bool) -> bool:
    if approx:
        tolerance = max(abs(expected) * 0.05, 0.01)
    elif "." in raw:
        places = len(raw.split(".", 1)[1].strip())
        tolerance = 0.5 * 10 ** -places + 1e-12
    else:
        tolerance = 0.5 + 1e-12  # rounded to nearest integer
    return abs(claimed - expected) <= tolerance


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    results: list[dict] = []
    taken: list[tuple[int, int]] = []

    def overlaps(span) -> bool:
        return any(span[0] < end and start < span[1]
                   for start, end in taken)

    for match in _LIST_RE.finditer(sentence):
        taken.append(match.span())
        values = [_num(v) for v in
                  re.findall(_NUM, match.group("values"))]
        what = ("variance" if "variance" in
                match.group("what").lower()
                else "standard deviation")
        kind = ("wrong_variance" if what == "variance"
                else "wrong_standard_deviation")
        qual = (match.group("qual") or "").lower() or None
        raw = match.group("claimed")
        claimed = _num(raw)
        approx = bool(match.group("approx"))
        label_values = ", ".join(_fmt(v) for v in values)
        if claimed < 0:
            results.append({
                "kind": "impossible_spread", "claim": claim,
                "detail": (f"{what} cannot be negative, "
                           f"not {_fmt(claimed)}")})
            continue
        mean = sum(values) / len(values)
        ss = sum((v - mean) ** 2 for v in values)
        pop_var = ss / len(values)
        sample_var = (ss / (len(values) - 1)
                      if len(values) > 1 else None)
        if what == "standard deviation":
            pop, sample = math.sqrt(pop_var), (
                math.sqrt(sample_var)
                if sample_var is not None else None)
        else:
            pop, sample = pop_var, sample_var
        if qual == "sample" and sample is None:
            results.append({
                "kind": kind, "claim": claim,
                "detail": (f"sample {what} of a single value "
                           f"is undefined (n - 1 = 0), "
                           f"not {_fmt(claimed)}")})
            continue
        if qual == "population":
            expected, label = pop, f"population {what}"
            ok = _matches(raw, claimed, expected, approx)
            detail = (f"{label} of {label_values} is "
                      f"{_fmt(expected)}, not {_fmt(claimed)}")
        elif qual == "sample":
            expected, label = sample, f"sample {what}"
            ok = _matches(raw, claimed, expected, approx)
            detail = (f"{label} of {label_values} is "
                      f"{_fmt(expected)}, not {_fmt(claimed)}")
        else:
            # Unqualified: either convention is a correct answer.
            ok = _matches(raw, claimed, pop, approx) or (
                sample is not None
                and _matches(raw, claimed, sample, approx))
            detail = (f"{what} of {label_values} is "
                      f"{_fmt(pop)} (population)"
                      + (f" or {_fmt(sample)} (sample)"
                         if sample is not None else "")
                      + f", not {_fmt(claimed)}")
        results.append({"kind": None, "claim": claim} if ok else {
            "kind": kind, "claim": claim, "detail": detail})

    for match in _ZSCORE_RE.finditer(sentence):
        if overlaps(match.span()):
            continue
        taken.append(match.span())
        value, mean, sd = (_num(match.group("value")),
                           _num(match.group("mean")),
                           _num(match.group("sd")))
        raw = match.group("claimed")
        claimed = _num(raw)
        if sd < 0:
            results.append({
                "kind": "impossible_spread", "claim": claim,
                "detail": (f"standard deviation cannot be "
                           f"negative, not {_fmt(sd)}")})
            continue
        if sd == 0:
            results.append({
                "kind": "wrong_z_score", "claim": claim,
                "detail": ("z-score with standard deviation 0 "
                           f"is undefined, not {_fmt(claimed)}")})
            continue
        expected = (value - mean) / sd
        if _matches(raw, claimed, expected,
                    bool(match.group("approx"))):
            results.append({"kind": None, "claim": claim})
        else:
            results.append({
                "kind": "wrong_z_score", "claim": claim,
                "detail": (f"z-score of {_fmt(value)} with mean "
                           f"{_fmt(mean)} and standard deviation "
                           f"{_fmt(sd)} is {_fmt(expected)}, "
                           f"not {_fmt(claimed)}")})

    for pattern, target in _RELATION_RES:
        for match in pattern.finditer(sentence):
            if overlaps(match.span()):
                continue
            taken.append(match.span())
            given = _num(match.group("given"))
            raw = match.group("claimed")
            claimed = _num(raw)
            approx = bool(match.group("approx"))
            if given < 0 or claimed < 0:
                bad = given if given < 0 else claimed
                name = ("variance" if (target == "sd") == (given < 0)
                        else "standard deviation")
                results.append({
                    "kind": "impossible_spread", "claim": claim,
                    "detail": (f"{name} cannot be negative, "
                               f"not {_fmt(bad)}")})
                continue
            if target == "sd":
                expected = math.sqrt(given)
                kind = "wrong_standard_deviation"
                detail = (f"standard deviation for variance "
                          f"{_fmt(given)} is {_fmt(expected)}, "
                          f"not {_fmt(claimed)}")
            else:
                expected = given ** 2
                kind = "wrong_variance"
                detail = (f"variance for standard deviation "
                          f"{_fmt(given)} is {_fmt(expected)}, "
                          f"not {_fmt(claimed)}")
            if _matches(raw, claimed, expected, approx):
                results.append({"kind": None, "claim": claim})
            else:
                results.append({"kind": kind, "claim": claim,
                                "detail": detail})

    for match in _NEGATIVE_RE.finditer(sentence):
        if overlaps(match.span()):
            continue
        taken.append(match.span())
        what = ("variance" if "variance" in
                match.group("what").lower()
                else "standard deviation")
        results.append({
            "kind": "impossible_spread", "claim": claim,
            "detail": (f"{what} cannot be negative, "
                       f"not {_fmt(_num(match.group('claimed')))}")})
    return results


def extract_variance(content: str) -> list[dict]:
    """Stated spread claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step variance issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_variance(step.content)
        results.append({
            "step": step,
            "variance_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def variance(traces, *, agent_name: str | None = None,
             tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated spread claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in VARIANCE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "variance_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["variance_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["variance_claims_checked"]
                agent["variance_claims_checked"] += result[
                    "variance_claims_checked"]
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
                "variance_claims_checked": result[
                    "variance_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong spread is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["variance_claims_checked"]
        by_agent.append({**agent, "variance_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["variance_error_rate"] is None,
        -(a["variance_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_variance_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_variance_claims": steps_with_claims,
        "variance_claims_checked": claims_checked,
        "variance_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "variance_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated spread claims in output steps are "
            "recomputed: the population variance of 2, 4, 4, "
            "4, 5, 5, 7 and 9 is 4 (sample 4.571429), its "
            "population standard deviation is 2, and the "
            "z-score of 70 with mean 50 and standard "
            "deviation 10 is 2. The judge checks that numbers "
            "appear in evidence, never squares a deviation, "
            "so wrong spread maths passes judging whenever "
            "its numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. An "
            "unqualified variance is accepted under either "
            "the population (divide by n) or sample (divide "
            "by n - 1) convention; a bare \"the variance is "
            "4\" with no list is not counted, and a negative "
            "variance or standard deviation is impossible. "
            "Rounding to the stated decimal places is "
            "honoured. Correct claims are counted, so the "
            "rate is null -- not zero -- when none was "
            "stated. Weighted variance, covariance and "
            "spelled-out numbers are not parsed."),
    }
