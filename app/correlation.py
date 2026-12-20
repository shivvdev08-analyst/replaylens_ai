"""Correlation audit: grounded numbers, wrong relationship maths.

The judge checks whether an answer's numbers appear in the
evidence. It never multiplies deviations. So "the correlation
between x values 1, 2, 3, 4 and y values 2, 4, 6, 8 is 0.9"
passes judging whenever those numbers are grounded -- even
though y = 2x exactly, so the correlation is 1 -- and "the
population covariance ... is 3" passes the same way, even
though it is 2.5 (sample 3.333333). The variance audit
recomputes spread of one series; this audit closes the
two-series gap, which matters for ML answers about feature
relationships and multicollinearity.

This audit extracts stated claims from output steps and
recomputes them:

- ``wrong_correlation`` / ``wrong_covariance`` -- Pearson
  correlation and population (divide by n) / sample
  (divide by n - 1) covariance of two stated series
  (``x values ... and y values ...``, ``x = [...] and
  y = [...]``, or stated pairs ``(1, 2), (2, 4), ...``).
  Correlation is identical under both conventions (the
  divisor cancels); an unqualified covariance is accepted
  if it matches EITHER convention, only a value matching
  neither is flagged, with both named. A constant series
  has covariance 0 but undefined correlation (zero
  variance in the denominator); sample covariance of one
  pair is undefined.
- ``wrong_correlation`` also covers r recomputed from a
  stated covariance and both standard deviations
  (r = covariance / (sd_x * sd_y)).
- ``wrong_r_squared`` -- "r is 0.8, so r-squared is 0.8"
  (it is 0.64; sign disappears when squaring).
- ``impossible_correlation`` -- a correlation outside
  [-1, 1], which no dataset can produce.

Rounding to the decimal places stated is honoured; an
explicitly approximate claim ("about 0.87") gets a 5%
tolerance. Correct claims are counted too, so the error
rate has a denominator: an agent that never states a
checkable claim has none checked, not a perfect score
(``correlation_error_rate`` is null then).

Honest scope: only explicit forms stating both series (or
covariance + both standard deviations, or r for
r-squared) and the claimed value in one sentence are
recomputed; series of unequal length are not counted (the
pairing is unknowable). Spearman/Kendall rank correlation,
partial correlation and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
CORRELATION_KINDS = ("wrong_correlation", "wrong_covariance",
                     "wrong_r_squared", "impossible_correlation")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_LIST = rf"{_NUM}(?:\s*,\s*{_NUM})*"
_APPROX = r"(?:about|around|roughly|approximately)"
_SERIES_RE = re.compile(
    rf"\b(?P<qual>population|sample)?\s*"
    rf"(?P<what>pearson\s+correlation(?:\s+coefficient)?|"
    rf"correlation(?:\s+coefficient)?|covariance)\s+"
    rf"(?:between|of|for)\s+"
    rf"(?:x\s*(?:values?|=|:)\s*\[?\s*)?(?P<xs>{_LIST})\s*\]?\s+"
    rf"(?:and|with)\s+"
    rf"(?:y\s*(?:values?|=|:)\s*\[?\s*)?(?P<ys>{_LIST})\s*\]?\s*"
    rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})",
    re.IGNORECASE)
_PAIRS_RE = re.compile(
    rf"\b(?P<qual>population|sample)?\s*"
    rf"(?P<what>pearson\s+correlation(?:\s+coefficient)?|"
    rf"correlation(?:\s+coefficient)?|covariance)\s+"
    rf"(?:of|for)\s+(?:the\s+)?pairs?\s+"
    rf"(?P<pairs>\(\s*{_NUM}\s*,\s*{_NUM}\s*\)"
    rf"(?:\s*,\s*\(\s*{_NUM}\s*,\s*{_NUM}\s*\))*)\s*"
    rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})",
    re.IGNORECASE)
_FROM_COV_RE = re.compile(
    rf"\bcorrelation(?:\s+coefficient)?\s+(?:with|from|given)\s+"
    rf"(?:a\s+)?covariance\s+(?:of\s+)?(?P<cov>{_NUM})\s+and\s+"
    rf"(?:standard\s+deviations?\s+(?:of\s+)?)?"
    rf"(?P<sdx>{_NUM})\s+and\s+(?P<sdy>{_NUM})\s*"
    rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})",
    re.IGNORECASE)
_R2_RES = (
    re.compile(
        rf"\br\s*(?:=|is)\s*(?P<r>{_NUM})\b[^.]*?"
        rf"\b(?:r[-\s]?squared|coefficient\s+of\s+determination)\s*"
        rf"(?:=|is)\s*(?P<approx>{_APPROX})?\s*(?P<claimed>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\b(?:r[-\s]?squared|coefficient\s+of\s+determination)\s+"
        rf"(?:for|when)\s+r\s*(?:=|is)\s*(?P<r>{_NUM})\s*"
        rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})",
        re.IGNORECASE),
)
_IMPOSSIBLE_RE = re.compile(
    rf"\bcorrelation(?:\s+coefficient)?\s*(?:=|is)\s*"
    rf"(?P<claimed>{_NUM})",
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
        tolerance = 0.5 + 1e-12
    return abs(claimed - expected) <= tolerance


def _check_series(claim, qual, what, xs, ys, raw, claimed, approx):
    """One series claim -> result dict, or None if not countable."""
    if len(xs) != len(ys) or not xs:
        return None  # pairing unknowable; not counted
    label = (f"x values {', '.join(_fmt(v) for v in xs)} and "
             f"y values {', '.join(_fmt(v) for v in ys)}")
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if "covariance" in what:
        pop = sxy / n
        sample = sxy / (n - 1) if n > 1 else None
        if qual == "sample" and sample is None:
            return {"kind": "wrong_covariance", "claim": claim,
                    "detail": ("sample covariance of a single pair "
                               "is undefined (n - 1 = 0), "
                               f"not {_fmt(claimed)}")}
        if qual == "population":
            ok = _matches(raw, claimed, pop, approx)
            detail = (f"population covariance between {label} is "
                      f"{_fmt(pop)}, not {_fmt(claimed)}")
        elif qual == "sample":
            ok = _matches(raw, claimed, sample, approx)
            detail = (f"sample covariance between {label} is "
                      f"{_fmt(sample)}, not {_fmt(claimed)}")
        else:
            ok = _matches(raw, claimed, pop, approx) or (
                sample is not None
                and _matches(raw, claimed, sample, approx))
            detail = (f"covariance between {label} is {_fmt(pop)} "
                      f"(population)"
                      + (f" or {_fmt(sample)} (sample)"
                         if sample is not None else "")
                      + f", not {_fmt(claimed)}")
        return ({"kind": None, "claim": claim} if ok else
                {"kind": "wrong_covariance", "claim": claim,
                 "detail": detail})
    # Correlation: divisor cancels, same under both conventions.
    if abs(claimed) > 1 and not _matches(raw, claimed, 1.0, approx) \
            and not _matches(raw, claimed, -1.0, approx):
        return {"kind": "impossible_correlation", "claim": claim,
                "detail": (f"correlation cannot be outside -1 to 1, "
                           f"not {_fmt(claimed)}")}
    if sxx == 0 or syy == 0 or n < 2:
        constant = "x" if sxx == 0 else "y"
        return {"kind": "wrong_correlation", "claim": claim,
                "detail": (f"correlation between {label} is "
                           f"undefined ({constant} is constant, "
                           f"zero variance), not {_fmt(claimed)}")}
    expected = sxy / math.sqrt(sxx * syy)
    if _matches(raw, claimed, expected, approx):
        return {"kind": None, "claim": claim}
    return {"kind": "wrong_correlation", "claim": claim,
            "detail": (f"correlation between {label} is "
                       f"{_fmt(expected)}, not {_fmt(claimed)}")}


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    results: list[dict] = []
    taken: list[tuple[int, int]] = []

    def overlaps(span) -> bool:
        return any(span[0] < end and start < span[1]
                   for start, end in taken)

    for pattern in (_SERIES_RE, _PAIRS_RE):
        for match in pattern.finditer(sentence):
            if overlaps(match.span()):
                continue
            if pattern is _PAIRS_RE:
                nums = [_num(v) for v in
                        re.findall(_NUM, match.group("pairs"))]
                xs, ys = nums[0::2], nums[1::2]
            else:
                xs = [_num(v) for v in
                      re.findall(_NUM, match.group("xs"))]
                ys = [_num(v) for v in
                      re.findall(_NUM, match.group("ys"))]
            result = _check_series(
                claim, (match.group("qual") or "").lower() or None,
                match.group("what").lower(), xs, ys,
                match.group("claimed"), _num(match.group("claimed")),
                bool(match.group("approx")))
            if result is None:
                continue
            taken.append(match.span())
            results.append(result)

    for match in _FROM_COV_RE.finditer(sentence):
        if overlaps(match.span()):
            continue
        taken.append(match.span())
        cov, sdx, sdy = (_num(match.group(k))
                         for k in ("cov", "sdx", "sdy"))
        raw, claimed = match.group("claimed"), _num(match.group("claimed"))
        approx = bool(match.group("approx"))
        if sdx <= 0 or sdy <= 0:
            results.append({
                "kind": "wrong_correlation", "claim": claim,
                "detail": ("correlation from covariance needs "
                           "positive standard deviations, not "
                           f"{_fmt(sdx)} and {_fmt(sdy)}")})
            continue
        expected = cov / (sdx * sdy)
        if abs(expected) > 1 + 1e-9:
            results.append({
                "kind": "impossible_correlation", "claim": claim,
                "detail": (f"covariance {_fmt(cov)} with standard "
                           f"deviations {_fmt(sdx)} and {_fmt(sdy)} "
                           f"implies correlation {_fmt(expected)}, "
                           "outside -1 to 1")})
        elif _matches(raw, claimed, expected, approx):
            results.append({"kind": None, "claim": claim})
        else:
            results.append({
                "kind": "wrong_correlation", "claim": claim,
                "detail": (f"correlation from covariance "
                           f"{_fmt(cov)} and standard deviations "
                           f"{_fmt(sdx)} and {_fmt(sdy)} is "
                           f"{_fmt(expected)}, not {_fmt(claimed)}")})

    for pattern in _R2_RES:
        for match in pattern.finditer(sentence):
            if overlaps(match.span()):
                continue
            taken.append(match.span())
            r = _num(match.group("r"))
            raw = match.group("claimed")
            claimed = _num(raw)
            if abs(r) > 1:
                results.append({
                    "kind": "impossible_correlation", "claim": claim,
                    "detail": (f"correlation cannot be outside -1 "
                               f"to 1, not {_fmt(r)}")})
                continue
            expected = r * r
            if _matches(raw, claimed, expected,
                        bool(match.group("approx"))):
                results.append({"kind": None, "claim": claim})
            else:
                results.append({
                    "kind": "wrong_r_squared", "claim": claim,
                    "detail": (f"r-squared for r = {_fmt(r)} is "
                               f"{_fmt(expected)}, "
                               f"not {_fmt(claimed)}")})

    for match in _IMPOSSIBLE_RE.finditer(sentence):
        if overlaps(match.span()):
            continue
        claimed = _num(match.group("claimed"))
        if abs(claimed) <= 1:
            continue  # bare in-range r: nothing to recompute
        taken.append(match.span())
        results.append({
            "kind": "impossible_correlation", "claim": claim,
            "detail": (f"correlation cannot be outside -1 to 1, "
                       f"not {_fmt(claimed)}")})
    return results


def extract_correlation(content: str) -> list[dict]:
    """Stated correlation claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step correlation issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_correlation(step.content)
        results.append({
            "step": step,
            "correlation_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def correlation(traces, *, agent_name: str | None = None,
             tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated correlation claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in CORRELATION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "correlation_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["correlation_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["correlation_claims_checked"]
                agent["correlation_claims_checked"] += result[
                    "correlation_claims_checked"]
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
                "correlation_claims_checked": result[
                    "correlation_claims_checked"],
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
        checked = agent["correlation_claims_checked"]
        by_agent.append({**agent, "correlation_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["correlation_error_rate"] is None,
        -(a["correlation_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_correlation_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_correlation_claims": steps_with_claims,
        "correlation_claims_checked": claims_checked,
        "correlation_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "correlation_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated covariance/correlation claims in output "
            "steps are recomputed: x values 1, 2, 3, 4 with "
            "y values 2, 4, 6, 8 have population covariance "
            "2.5 (sample 3.333333) and correlation 1, since "
            "y = 2x exactly. The judge checks that numbers "
            "appear in evidence, never multiplies deviations, "
            "so wrong correlation maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly "
            "that case. Correlation is the same under "
            "population and sample conventions (the divisor "
            "cancels); an unqualified covariance is accepted "
            "under either. A constant series has covariance "
            "0 but undefined correlation, and a correlation "
            "outside -1 to 1 is impossible. Rounding to the "
            "stated decimal places is honoured. Correct "
            "claims are counted, so the rate is null -- not "
            "zero -- when none was stated. Spearman/Kendall "
            "rank correlation and spelled-out numbers are "
            "not parsed."),
    }
