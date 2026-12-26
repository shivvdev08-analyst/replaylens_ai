"""Uniform-distribution audit: range is not the mean.

Uniform claims confuse the width of the interval with
its centre and spread: "uniform on [2, 8], so the mean
is 6" passes judging whenever 6 is grounded, even
though 6 is the range b - a and the mean is the
midpoint (a + b) / 2 = 5. The same family quotes
variance = (b - a)^2 = 36 (the /12 dropped; variance
is (b - a)^2 / 12 = 3), standard deviation = variance,
density = b - a (the density is 1 / (b - a) = 0.167
inside the interval, 0 outside), the wrong tail
P(X <= 6) = 0.333 (that is P(X > 6); the CDF is
(x - a) / (b - a) = 0.667), and a non-zero P(X = x)
for a continuous variable.

This audit extracts stated tail-probability, mean,
variance, standard-deviation, median and density
claims from output steps and recomputes them from the
interval [a, b] stated in the same sentence:

- ``wrong_probability`` -- P(X <= x) = (x - a)/(b - a)
  clamped to [0, 1], P(X > x) = 1 minus that; the
  swapped tail and P(X = x) quoted non-zero are named.
- ``wrong_mean`` -- (a + b) / 2; the range b - a and
  (b - a) / 2 quoted as the mean are named traps.
- ``wrong_variance`` -- (b - a)^2 / 12; (b - a)^2 with
  the /12 dropped is the named trap.
- ``wrong_standard_deviation`` -- (b - a) / sqrt(12);
  the variance quoted as sd is named.
- ``wrong_median`` -- (a + b) / 2, equal to the mean.
- ``wrong_density`` -- 1 / (b - a) inside [a, b], 0
  outside; b - a quoted as density is named.
- ``invalid_configuration`` -- a >= b, probability
  outside [0, 1], negative variance/sd.

Correct claims are counted too, so the error rate has
a denominator (``uniform_error_rate`` is null when
none was stated). Honest scope: the sentence must say
"uniform" and state the interval ([a, b], "between a
and b", "from a to b", or a = .., b = ..) with the
claim; discrete-uniform and interval-probability
claims are not parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

UNIFORM_KINDS = (
    "wrong_probability",
    "wrong_mean",
    "wrong_variance",
    "wrong_standard_deviation",
    "wrong_median",
    "wrong_density",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"\bdiscrete\b|given\s+that|conditional",
    re.IGNORECASE)
_INTERVAL_RES = (
    re.compile(
        rf"\[\s*(?P<a>{_NUM})\s*,\s*(?P<b>{_NUM})\s*\]"),
    re.compile(
        rf"\bbetween\s+(?P<a>{_NUM})\s+and\s+(?P<b>{_NUM})\b",
        re.IGNORECASE),
    re.compile(
        rf"\bfrom\s+(?P<a>{_NUM})\s+to\s+(?P<b>{_NUM})\b",
        re.IGNORECASE),
    re.compile(
        rf"\ba\s*=\s*(?P<a>{_NUM})\b[^.]*?\bb\s*=\s*(?P<b>{_NUM})\b",
        re.IGNORECASE),
)
_TAIL_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>)\s*"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_TAIL_WORDS_RE = re.compile(
    r"probability\s+(?:that\s+)?X\s+is\s+"
    r"(?P<dir>below|less\s+than|under|above|"
    r"greater\s+than|over)\s+"
    rf"(?P<x>{_NUM})\b[^=]{{0,30}}?\b(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_POINT_PX_RE = re.compile(
    r"P\(\s*X\s*=\s*"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_MEAN_RE = re.compile(
    r"\bmean\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_VARIANCE_RE = re.compile(
    r"\bvariance\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_SD_RE = re.compile(
    r"(?:standard\s+deviation|(?-i:\bSD\b))\s*"
    r"(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_MEDIAN_RE = re.compile(
    r"\bmedian\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_DENSITY_RE = re.compile(
    r"(?:density\s+at\s+(?:x\s*=\s*)?|(?-i:\bf\())"
    rf"(?P<x>{_NUM})\)?\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_DENSITY_BARE_RE = re.compile(
    r"\bdensity\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _check(results, kind, label, raw, expected, claim,
           approx, workings, traps, percent=False):
    claimed = _num(raw.replace("%", "").strip())
    if percent:
        claimed /= 100.0
    tolerance = _tolerance(
        raw.replace("%", "").strip(), 1.0,
        expected * 100.0 if percent else expected, approx)
    if percent:
        tolerance /= 100.0
    if abs(claimed - expected) <= tolerance:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(tolerance, 0.000001), expected, traps)
    results.append(_issue(kind, claim, detail))


def _sentence_claims(sentence: str) -> list[dict]:
    if "uniform" not in sentence.lower():
        return []
    if _SKIP_RE.search(sentence):
        return []
    interval = None
    for pattern in _INTERVAL_RES:
        interval = pattern.search(sentence)
        if interval is not None:
            break
    if interval is None:
        return []
    tail_matches = (list(_TAIL_PX_RE.finditer(sentence))
                    + list(_TAIL_WORDS_RE.finditer(sentence)))
    point_matches = list(_POINT_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    density_match = _DENSITY_RE.search(sentence)
    density_bare = (None if density_match is not None
                    else _DENSITY_BARE_RE.search(sentence))
    if (not tail_matches and not point_matches
            and mean_match is None
            and variance_match is None
            and sd_match is None and median_match is None
            and density_match is None
            and density_bare is None):
        return []
    a = _num(interval.group("a"))
    b = _num(interval.group("b"))
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    if a >= b:
        results.append(_issue(
            "invalid_configuration", claim,
            f"a uniform interval [{_fmt(a)}, {_fmt(b)}] "
            "is impossible: the lower bound a must be "
            "below the upper bound b"))
        return results
    width = b - a
    mean = (a + b) / 2.0
    variance = width * width / 12.0
    sd = width / math.sqrt(12.0)
    density = 1.0 / width

    for match in tail_matches:
        x = _num(match.group("x"))
        raw = match.group("value")
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        cdf = min(1.0, max(0.0, (x - a) / width))
        op = match.groupdict().get("op")
        if op is not None:
            upper = op in (">", ">=", "≥")
            label = f"P(X {op} {_fmt(x)})"
        else:
            upper = match.group("dir").lower() in (
                "above", "greater than", "over")
            label = (f"P(X {'>' if upper else '<'} "
                     f"{_fmt(x)})")
        expected = 1.0 - cdf if upper else cdf
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"P(X <= x) = (x - a) / (b - a) = "
            f"({_fmt(x)} - {_fmt(a)}) / {_fmt(width)} "
            f"= {_fmt(cdf)}; the upper tail is 1 "
            "minus that",
            [(1.0 - expected,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the two tails sum to 1"),
             (min(1.0, max(0.0, x / width))
              if a != 0 else None,
              "x / (b - a) with the lower bound a "
              "forgotten -- the CDF measures from a, "
              "(x - a) / (b - a)")],
            percent="%" in raw)
    for match in point_matches:
        x = _num(match.group("x"))
        raw = match.group("value")
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                "0 and 1, and P(X = x) is exactly 0 "
                "for a continuous uniform variable"))
            continue
        _check(
            results, "wrong_probability",
            f"P(X = {_fmt(x)})", raw, 0.0, claim, approx,
            "a single point has no width, so its "
            "probability under a continuous "
            "uniform curve is 0; only intervals "
            "have area",
            [(density if a <= x <= b else None,
              "the density 1 / (b - a) quoted as a "
              "probability -- density is height, "
              "probability is area")],
            percent="%" in raw)
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), mean, claim, approx,
            f"a uniform mean is the midpoint "
            f"(a + b) / 2 = ({_fmt(a)} + {_fmt(b)}) / 2",
            [(width if width != mean else None,
              "b - a, the range, quoted as the mean "
              "-- the mean is the midpoint "
              "(a + b) / 2, not the width"),
             (width / 2.0 if a != 0 else None,
              "(b - a) / 2 quoted as the mean -- that "
              "is the midpoint only when a = 0; here "
              "it is (a + b) / 2")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here variance = "
                f"(b - a)^2 / 12 = {_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                f"a uniform variance is "
                f"(b - a)^2 / 12 = {_fmt(width)}^2 / 12",
                [(width * width,
                  "(b - a)^2 with the /12 dropped -- "
                  "the variance is (b - a)^2 / 12"),
                 (width / 12.0,
                  "(b - a) / 12 with the square dropped "
                  "-- the variance is (b - a)^2 / 12")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is (b - a) / sqrt(12) = {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd,
                claim, approx,
                "the sd of a uniform is "
                "(b - a) / sqrt(12)",
                [(variance if variance != sd else None,
                  "the variance (b - a)^2 / 12 quoted as "
                  "the standard deviation -- the sd is "
                  "its square root, (b - a) / sqrt(12)")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), mean, claim, approx,
            "a uniform is symmetric, so its median "
            "equals its mean, (a + b) / 2",
            [(width if width != mean else None,
              "b - a, the range, quoted as the median "
              "-- the median is the midpoint "
              "(a + b) / 2")])
    if density_match is not None or density_bare is not None:
        match = density_match or density_bare
        if density_match is not None:
            x = _num(density_match.group("x"))
            expected = density if a <= x <= b else 0.0
            label = f"the density at x = {_fmt(x)}"
            workings = (
                f"f(x) = 1 / (b - a) = 1 / {_fmt(width)} "
                f"inside [{_fmt(a)}, {_fmt(b)}], 0 outside")
        else:
            expected = density
            label = "the density"
            workings = f"f(x) = 1 / (b - a) = 1 / {_fmt(width)}"
        _check(
            results, "wrong_density", label,
            match.group("value"), expected, claim, approx,
            workings,
            [(width if width != expected else None,
              "b - a, the range, quoted as the density "
              "-- the density is its reciprocal, "
              "1 / (b - a), so the total area is 1")])
    return results


def extract_uniform(content: str) -> list[dict]:
    """Stated uniform tail/mean/variance/sd/median/density claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step uniform-distribution issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_uniform(step.content)
        results.append({
            "step": step,
            "uniform_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def uniform(traces, *,
            agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong uniform maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in UNIFORM_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "uniform_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["uniform_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["uniform_claims_checked"] += checked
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
                "uniform_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["uniform_claims_checked"]
        by_agent.append({
            **agent, "uniform_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["uniform_error_rate"] is None,
        -(a["uniform_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_uniform_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_uniform_claims": steps_with_claims,
        "uniform_claims_checked": claims_checked,
        "uniform_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "uniform_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated uniform tail-probability, mean, "
            "variance, standard-deviation, median and "
            "density claims in output steps are "
            "recomputed from the interval [a, b] stated "
            "with them -- so uniform on [2, 8] gives "
            "mean (a + b) / 2 = 5, not 6 (6 is the "
            "range b - a), variance (b - a)^2 / 12 = 3, "
            "density 1 / (b - a) = 0.167, "
            "P(X <= 6) = 0.667 and P(X > 6) = 0.333, "
            "not the other way round, and P(X = 6) = 0 "
            "for a continuous variable. Discrete and "
            "conditional sentences are not parsed. The "
            "judge checks that numbers appear in "
            "evidence, never recomputes (x - a) / "
            "(b - a), so wrong uniform maths passes "
            "judging whenever its numbers are grounded "
            "-- judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
