"""Exponential-distribution audit: rate is not the mean.

Exponential claims swap the rate lambda with its
reciprocal: "exponential with lambda = 0.5, so the
mean is 0.5" passes judging whenever 0.5 is grounded,
even though lambda is events per unit time and the
mean waiting time is 1 / lambda = 2. The same family
quotes variance = 1 / lambda (that is the mean; the
variance is 1 / lambda^2 = 4), standard deviation =
variance (the sd equals the mean, 2), the median as
the mean (median = ln(2) / lambda = 1.386), the wrong
tail P(X <= x) = e^(-lambda x) (that is P(X > x); the
CDF is 1 - e^(-lambda x)), a density with the lambda
dropped (f(x) = lambda e^(-lambda x)), and a non-zero
P(X = x) for a continuous variable, where any single
point has probability 0.

This audit extracts stated tail-probability, mean,
variance, standard-deviation, median and density
claims from output steps and recomputes them from the
lambda stated in the same sentence:

- ``wrong_probability`` -- P(X > x) = e^(-lambda x),
  P(X <= x) = 1 - e^(-lambda x); the swapped tail and
  P(X = x) quoted non-zero are named traps.
- ``wrong_mean`` -- 1 / lambda; lambda itself quoted
  as the mean is the named trap.
- ``wrong_variance`` -- 1 / lambda^2; 1 / lambda (the
  mean) quoted as the variance is the named trap.
- ``wrong_standard_deviation`` -- 1 / lambda (equal
  to the mean); the variance quoted as sd is named.
- ``wrong_median`` -- ln(2) / lambda; the mean quoted
  as the median is the named trap.
- ``wrong_density`` -- f(x) = lambda e^(-lambda x);
  dropping the lambda is named.
- ``invalid_configuration`` -- lambda <= 0,
  probability outside [0, 1], negative
  mean/variance/sd/median.

Correct claims are counted too, so the error rate has
a denominator (``exponential_error_rate`` is null when
none was stated). Honest scope: the sentence must say
"exponential" and state lambda (symbol, word or
"rate") with the claim; memoryless-property,
conditional and interval claims are not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

EXPONENTIAL_KINDS = (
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
    r"\bbetween\b|memoryless|given\s+that|conditional",
    re.IGNORECASE)
_LAMBDA_RE = re.compile(
    r"(?:\blambda\b|λ|\brate\b)\s*(?:is|was|=|:)?\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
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
    if "exponential" not in sentence.lower():
        return []
    if _SKIP_RE.search(sentence):
        return []
    lambda_match = _LAMBDA_RE.search(sentence)
    if lambda_match is None:
        return []
    tail_matches = (list(_TAIL_PX_RE.finditer(sentence))
                    + list(_TAIL_WORDS_RE.finditer(sentence)))
    point_matches = list(_POINT_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    density_match = _DENSITY_RE.search(sentence)
    if (not tail_matches and not point_matches
            and mean_match is None
            and variance_match is None
            and sd_match is None and median_match is None
            and density_match is None):
        return []
    lam = _num(lambda_match.group("value"))
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    if lam <= 0:
        results.append(_issue(
            "invalid_configuration", claim,
            f"an exponential lambda of {_fmt(lam)} is "
            "impossible: lambda is a rate and must be "
            "positive"))
        return results
    mean = 1.0 / lam
    variance = mean * mean
    median = math.log(2.0) / lam

    for match in tail_matches:
        x = _num(match.group("x"))
        raw = match.group("value")
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        survival = math.exp(-lam * x)
        op = match.groupdict().get("op")
        if op is not None:
            upper = op in (">", ">=", "≥")
            label = f"P(X {op} {_fmt(x)})"
        else:
            upper = match.group("dir").lower() in (
                "above", "greater than", "over")
            label = (f"P(X {'>' if upper else '<'} "
                     f"{_fmt(x)})")
        expected = survival if upper else 1.0 - survival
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
            f"e^(-lambda x) = e^(-{_fmt(lam)} * "
            f"{_fmt(x)}) = {_fmt(survival)} is the "
            "survival tail P(X > x); the CDF "
            "P(X <= x) is 1 minus that",
            [(1.0 - expected,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the two tails sum to 1"),
             (math.exp(-x / lam) if lam != 1 else None,
              "e^(-x / lambda) -- the mean 1 / lambda "
              "used as the rate; the exponent is "
              "-lambda x")],
            percent="%" in raw)
    for match in point_matches:
        x = _num(match.group("x"))
        raw = match.group("value")
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        density = lam * math.exp(-lam * x)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                "0 and 1, and P(X = x) is exactly 0 "
                "for a continuous exponential variable"))
            continue
        _check(
            results, "wrong_probability",
            f"P(X = {_fmt(x)})", raw, 0.0, claim, approx,
            "a single point has no width, so its "
            "probability under a continuous "
            "exponential curve is 0; only intervals "
            "have area",
            [(density,
              "the density f(x) quoted as a "
              "probability -- density is height, "
              "probability is area")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(_num(raw))} is "
                "impossible: an exponential waiting "
                f"time has mean 1 / lambda = "
                f"{_fmt(mean)}"))
        else:
            _check(
                results, "wrong_mean", "the mean",
                raw, mean, claim, approx,
                f"an exponential mean is 1 / lambda = "
                f"1 / {_fmt(lam)}",
                [(lam if lam != 1 else None,
                  "lambda itself quoted as the mean -- "
                  "lambda is the rate (events per unit "
                  "time); the mean wait is its "
                  "reciprocal, 1 / lambda")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here variance = "
                f"1 / lambda^2 = {_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                f"an exponential variance is "
                f"1 / lambda^2 = 1 / {_fmt(lam)}^2",
                [(mean if lam != 1 else None,
                  "1 / lambda, the mean, quoted as the "
                  "variance -- the variance is the "
                  "mean squared, 1 / lambda^2")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is 1 / lambda = {_fmt(mean)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, mean,
                claim, approx,
                "the sd of an exponential equals its "
                "mean, 1 / lambda",
                [(variance if lam != 1 else None,
                  "the variance 1 / lambda^2 quoted as "
                  "the standard deviation -- the sd is "
                  "its square root, 1 / lambda")])
    if median_match is not None:
        raw = median_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                "impossible: it is ln(2) / lambda = "
                f"{_fmt(median)} here"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                f"an exponential median is "
                f"ln(2) / lambda = 0.693 / {_fmt(lam)}",
                [(mean if lam != 1 else None,
                  "the mean 1 / lambda quoted as the "
                  "median -- the long right tail pulls "
                  "the mean above the median, "
                  "ln(2) / lambda")])
    if density_match is not None:
        x = _num(density_match.group("x"))
        expected = lam * math.exp(-lam * x)
        _check(
            results, "wrong_density",
            f"the density at x = {_fmt(x)}",
            density_match.group("value"), expected,
            claim, approx,
            f"f(x) = lambda e^(-lambda x) with "
            f"lambda = {_fmt(lam)}, x = {_fmt(x)}",
            [(math.exp(-lam * x) if lam != 1 else None,
              "e^(-lambda x) with the lambda dropped "
              "-- that is the survival probability "
              "P(X > x), not the density")])
    return results


def extract_exponential(content: str) -> list[dict]:
    """Stated exponential tail/mean/variance/sd/median/density claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step exponential-distribution issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_exponential(step.content)
        results.append({
            "step": step,
            "exponential_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def exponential(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong exponential maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in EXPONENTIAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "exponential_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["exponential_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["exponential_claims_checked"] += checked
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
                "exponential_claims_checked": checked,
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
        checked = agent["exponential_claims_checked"]
        by_agent.append({
            **agent, "exponential_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["exponential_error_rate"] is None,
        -(a["exponential_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_exponential_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_exponential_claims": steps_with_claims,
        "exponential_claims_checked": claims_checked,
        "exponential_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "exponential_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated exponential tail-probability, mean, "
            "variance, standard-deviation, median and "
            "density claims in output steps are "
            "recomputed from the lambda stated with "
            "them -- so lambda = 0.5 gives mean "
            "1 / lambda = 2, not 0.5 (lambda is the "
            "rate), variance 1 / lambda^2 = 4, "
            "P(X > 2) = e^(-1) = 0.368 and "
            "P(X <= 2) = 0.632, not the other way "
            "round, and P(X = 2) = 0 for a continuous "
            "variable. Memoryless, conditional and "
            "interval sentences are not parsed. The "
            "judge checks that numbers appear in "
            "evidence, never recomputes e^(-lambda x), "
            "so wrong exponential maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
