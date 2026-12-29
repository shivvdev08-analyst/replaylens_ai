"""Arcsine audit: U-shaped, not uniform.

An arcsine variable on (a, b) has density
1/(pi*sqrt((x-a)*(b-x))) -- it piles up at
both endpoints and is thinnest in the
middle, the opposite of the bell shape
people picture, and not the flat uniform
on the same interval either. Mean and
median are both the midpoint (a+b)/2, but
the variance is (b-a)^2/8, not the uniform
(b-a)^2/12, the CDF is
(2/pi)*arcsin(sqrt((x-a)/(b-a))) (so on
(0, 1), P(X <= 0.25) = 1/3, not 0.25), and
the density peaks -- unboundedly -- at
both endpoints a and b, while the midpoint
is where it is lowest: f(0.5) = 0.6366 on
(0, 1). "Arcsine distribution with a = 0
and b = 1, so the variance is 0.0833"
passes judging whenever 0.0833 is
grounded, even though that is the uniform
variance: the true variance is 0.125, sd
0.3536. Bounded support also means every
moment exists: claiming an infinite
mean/variance is always wrong here.

This audit extracts stated tail/point-
probability, density, mean, variance,
standard-deviation, median and mode claims
and recomputes them from a and b stated
in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(a >= b, probability outside [0, 1],
mean/median/mode outside [a, b],
variance above (b-a)^2/4 or sd above
(b-a)/2 -- the maxima on [a, b] --
negative variance/sd/density).
Correct claims are counted, so the rate is
null when none stated. Honest scope:
sentence must say "arcsine distribution"
(or arcsine-distributed) and state a and
b with the claim -- a bare Arcsine(a, b)
pair is not parsed and conditional
sentences are not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

ARCSINE_KINDS = (
    "wrong_probability", "wrong_density",
    "wrong_mean", "wrong_variance",
    "wrong_standard_deviation", "wrong_median",
    "wrong_mode", "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\barcsine[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_A_RES = (
    re.compile(
        rf"\blower\s+(?:endpoint|bound)\s+a\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\ba\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_B_RES = (
    re.compile(
        rf"\bupper\s+(?:endpoint|bound)\s+b\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bb\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_DENSITY_RES = (
    re.compile(
        rf"\bf\(\s*(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)\s*"
        rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"density\s+(?:at\s+)?(?:x\s*=\s*)?(?P<x>{_NUM})"
        rf"\s*(?:is|was|=|:)\s*{_APPROX}(?P<value>{_NUM})",
        re.IGNORECASE),
)
_INFINITE = (
    r"(?:infinite|infinity|undefined|"
    r"does\s+not\s+exist|doesn't\s+exist|"
    r"not\s+finite|no\s+finite\s+\w+)")
_MEAN_RE = re.compile(
    r"\bmean\s*(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_VARIANCE_RE = re.compile(
    r"\bvariance\s*(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_SD_RE = re.compile(
    r"(?:standard\s+deviation|(?-i:\bSD\b))\s*"
    r"(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_MEDIAN_RE = re.compile(
    r"\bmedian\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_MODE_RE = re.compile(
    r"\bmode\s*(?:is|was|=|:)\s*"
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


def _cdf(x, a, b):
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    return (2.0 / math.pi) * math.asin(
        math.sqrt((x - a) / (b - a)))


def _density(x, a, b):
    if x < a or x > b:
        return 0.0
    if x == a or x == b:
        return math.inf
    return 1.0 / (math.pi * math.sqrt((x - a) * (b - x)))


def _mean(a, b):
    return (a + b) / 2.0


def _variance(a, b):
    return (b - a) ** 2 / 8.0


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    a_match = _first(_A_RES, sentence)
    b_match = _first(_B_RES, sentence)
    if a_match is None or b_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    density_matches = [
        match for pat in _DENSITY_RES
        for match in pat.finditer(sentence)]
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and not density_matches
            and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    a = _num(a_match.group("value"))
    b = _num(b_match.group("value"))
    if a >= b:
        return [_issue(
            "invalid_configuration", claim,
            f"a = {_fmt(a)}, b = {_fmt(b)} is "
            "impossible: an arcsine variable "
            "lives on (a, b), so the lower "
            "endpoint a must be below b")]

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        if op == "=":
            expected = 0.0
        elif op in ("<=", "≤", "<"):
            expected = _cdf(x, a, b)
        else:
            expected = 1.0 - _cdf(x, a, b)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        uniform = min(max((x - a) / (b - a), 0.0), 1.0)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"arcsine distribution with a = "
            f"{_fmt(a)} and b = {_fmt(b)}: "
            "P(X <= x) = (2/pi)*arcsin("
            "sqrt((x-a)/(b-a))) on (a, b) "
            "(0 at and below a, 1 at and above "
            "b) -- mass piles up at the "
            "endpoints, so the CDF rises "
            "fastest near a and b",
            [(_density(x, a, b) if op == "="
              and math.isfinite(_density(x, a, b))
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (uniform if op != "=" else None,
              "the uniform CDF (x-a)/(b-a) quoted -- "
              "that is a flat density on (a, b); the "
              "arcsine density is U-shaped, so more "
              "mass sits near the endpoints"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the CDF and survival sum to 1")],
            percent="%" in raw)
    for match in density_matches:
        x, raw = _num(match.group("x")), match.group("value")
        label = f"the density f({_fmt(x)})"
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a density of {_fmt(_num(raw))} is "
                "impossible: densities are never "
                "negative (here the density is "
                + (f"{_fmt(_density(x, a, b))})"
                   if math.isfinite(_density(x, a, b))
                   else "unbounded)")))
            continue
        if not math.isfinite(_density(x, a, b)):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is not {_fmt(_num(raw))}: "
                "the arcsine density is unbounded "
                "at both endpoints a and b, so no "
                "finite density holds there"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, a, b), claim, approx,
            "an arcsine density is "
            "1/(pi*sqrt((x-a)*(b-x))) on "
            "(a, b), 0 outside, lowest at the "
            "midpoint and unbounded at the "
            "endpoints",
            [(_cdf(x, a, b),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (1.0 / (b - a),
              "1/(b-a) quoted as the density -- that "
              "is the flat uniform density on (a, b); "
              "the arcsine density varies with x")])
    # Bounded support: every moment exists, so an
    # infinite claim is always wrong.
    for match, kind, label, finite in (
            (mean_match, "wrong_mean", "mean",
             lambda: _mean(a, b)),
            (variance_match, "wrong_variance",
             "variance", lambda: _variance(a, b)),
            (sd_match, "wrong_standard_deviation",
             "standard deviation",
             lambda: math.sqrt(_variance(a, b)))):
        if match is None:
            continue
        if match.group("infinite"):
            results.append(_issue(
                kind, claim,
                f"the {label} is not infinite: an "
                "arcsine variable lives on "
                f"({_fmt(a)}, {_fmt(b)}), so every "
                f"moment exists and the {label} "
                f"equals {_fmt(finite())}"))
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if kind == "wrong_mean" and not a <= claimed <= b:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(claimed)} is "
                f"impossible: the support is "
                f"({_fmt(a)}, {_fmt(b)}), so the "
                "mean lies inside it (here "
                f"{_fmt(finite())})"))
            continue
        if kind == "wrong_variance" and (
                claimed < 0
                or claimed > (b - a) ** 2 / 4.0):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(claimed)} is "
                "impossible: a variable on "
                f"[{_fmt(a)}, {_fmt(b)}] has "
                "variance between 0 and "
                f"{_fmt((b - a) ** 2 / 4.0)} "
                f"(here {_fmt(finite())})"))
            continue
        if kind == "wrong_standard_deviation" and (
                claimed < 0 or claimed > (b - a) / 2.0):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(claimed)} is impossible: a "
                f"variable on [{_fmt(a)}, "
                f"{_fmt(b)}] has sd between 0 and "
                f"{_fmt((b - a) / 2.0)} "
                f"(here {_fmt(finite())})"))
            continue
        workings = {
            "wrong_mean": (
                "an arcsine mean is the midpoint "
                "(a+b)/2 -- the U-shape is "
                "symmetric about it"),
            "wrong_variance": (
                "an arcsine variance is "
                "(b-a)^2/8 -- the endpoint pile-up "
                "spreads it wider than a uniform"),
            "wrong_standard_deviation": (
                "an arcsine sd is (b-a)/(2*sqrt(2)), "
                "the square root of (b-a)^2/8"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite(), claim, approx, workings,
            [((b - a) ** 2 / 12.0
              if kind == "wrong_variance" else None,
              "(b-a)^2/12 quoted as the variance -- "
              "that is the uniform variance on "
              "(a, b); the arcsine mass at the "
              "endpoints makes it (b-a)^2/8"),
             ((b - a) / math.sqrt(12.0)
              if kind == "wrong_standard_deviation"
              else None,
              "(b-a)/sqrt(12) quoted as the sd -- "
              "that is the uniform sd on (a, b); "
              "the arcsine sd is (b-a)/(2*sqrt(2))"),
             (math.sqrt(_variance(a, b))
              if kind == "wrong_variance" else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (_variance(a, b)
              if kind == "wrong_standard_deviation"
              else None,
              "the variance quoted as the "
              "standard deviation -- the sd is "
              "its square root")])
    if median_match is not None:
        raw = median_match.group("value")
        if not a <= _num(raw) <= b:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                f"impossible: the support is "
                f"({_fmt(a)}, {_fmt(b)}), so the "
                "median lies inside it (here "
                f"{_fmt(_mean(a, b))})"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, _mean(a, b), claim, approx,
                "an arcsine median is the midpoint "
                "(a+b)/2 -- the U-shape is "
                "symmetric, so half the mass lies "
                "on each side of it",
                [(a,
                  "the lower endpoint a quoted as the "
                  "median -- the density peaks there, "
                  "but half the mass lies above the "
                  "midpoint, not above a"),
                 (b,
                  "the upper endpoint b quoted as the "
                  "median -- the density peaks there, "
                  "but half the mass lies below the "
                  "midpoint, not below b")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if not a <= claimed <= b:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                f"impossible: the support is "
                f"({_fmt(a)}, {_fmt(b)}), so the "
                "density peaks at its endpoints"))
        elif claimed in (a, b):
            results.append({"kind": None, "claim": claim})
        else:
            midpoint = _mean(a, b)
            detail = (
                f"the mode is not {_fmt(claimed)}: "
                "the arcsine density is U-shaped "
                f"and peaks (unboundedly) at both "
                f"endpoints {_fmt(a)} and "
                f"{_fmt(b)}, not in between")
            if abs(claimed - midpoint) <= max(
                    _tolerance(raw, 1.0, midpoint, approx),
                    0.000001):
                detail += (
                    "; the midpoint quoted as the "
                    "mode -- that is where the "
                    "density is lowest, the opposite "
                    "of a peak")
            results.append(_issue(
                "wrong_mode", claim, detail))
    return results


def extract_arcsine(content: str) -> list[dict]:
    """Stated arcsine-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_arcsine(step.content)
        results.append({
            "step": step,
            "arcsine_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def arcsine(traces, *,
            agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong arcsine maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in ARCSINE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "arcsine_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["arcsine_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["arcsine_claims_checked"] += checked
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
                "arcsine_claims_checked": checked,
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
        checked = agent["arcsine_claims_checked"]
        by_agent.append({
            **agent, "arcsine_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["arcsine_error_rate"] is None,
        -(a["arcsine_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_arcsine_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_arcsine_claims": steps_with_claims,
        "arcsine_claims_checked": claims_checked,
        "arcsine_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "arcsine_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated arcsine tail/point-"
            "probability, density, mean, "
            "variance, standard-deviation, "
            "median and mode claims in output "
            "steps are recomputed from a and "
            "b stated with them -- so an "
            "arcsine distribution with a = 0 "
            "and b = 1 has mean and median "
            "0.5, variance 0.125, sd 0.3536, "
            "P(X <= 0.25) = 0.3333, f(0.5) = "
            "0.6366 and modes at both "
            "endpoints, not the uniform "
            "variance 0.0833, P(X <= 0.25) = "
            "0.25 or a midpoint mode; bounded "
            "support means an infinite "
            "mean/variance claim is always "
            "wrong. Conditional sentences are "
            "not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes the (2/pi)*arcsin CDF "
            "or asks whether this is uniform, "
            "so wrong arcsine maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true "
            "on a worst step is exactly that "
            "case. Correct claims are "
            "counted, so the rate is null -- "
            "not zero -- when none was "
            "stated."),
    }
