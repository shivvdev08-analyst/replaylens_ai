"""Logarithmic audit: P(X = k) = c p^k / k.

A logarithmic (log-series) variable takes
integer values k = 1, 2, 3, ... with
probability c p^k / k, where 0 < p < 1
and c = -1/ln(1 - p) is the normalising
constant -- p^k / k alone is not a
probability. For p = 0.5, c = 1.4427, so
P(X = 1) = c p = 0.7213, not p = 0.5 and
not the unnormalised 0.5. The mean is
-p / ((1 - p) ln(1 - p)) = c p / (1 - p)
-- 1.4427 at p = 0.5, not the geometric
means p/(1 - p) = 1 or 1/(1 - p) = 2 --
and the variance is
-p (ln(1 - p) + p) / ((1 - p)^2 ln^2(1 - p))
= 0.804 at p = 0.5, not the mean (that is
Poisson) and not E[X^2] = 2.8854. The mode
is always 1; the median is 1 at p = 0.5
but 2 at p = 0.9, where P(X = 1) = 0.3909
< 0.5 and the mean is 3.9087. Support
starts at 1, so P(X = 0) = 0 always.
"logarithmic distribution with p = 0.5, so
the mean is 1" passes judging whenever 1
is grounded.

This audit extracts stated tail/point-
probability, mean, variance, standard-
deviation, median and mode claims and
recomputes them from p stated in the same
sentence. Kinds: wrong_probability,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(p outside (0, 1), probability outside
[0, 1], negative variance/sd, non-integer
mode -- the support is the positive
integers). Correct claims are counted, so
the rate is null when none stated. Honest
scope: sentence must say "logarithmic
distribution" (or log-series distribution
/ logarithmic variable) and state p with
the claim -- a bare Logarithmic(0.5) is
not parsed, and conditional sentences are
not parsed. "About" widens tolerance
to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

LOGARITHMIC_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_median", "wrong_mode",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\b(?:logarithmic|log[-\s]series)[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_PARAM_RE = re.compile(
    rf"\bp\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*\+?"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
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
    if not approx and kind in (
            "wrong_probability", "wrong_median",
            "wrong_mode"):
        tolerance = min(tolerance, 0.05)
    trap_hit = not approx and any(
        value is not None and math.isfinite(value)
        and abs(value - expected) > 1e-9
        and abs(claimed - value) <= 0.001
        and abs(claimed - value)
        < abs(claimed - expected)
        for value, _ in traps)
    if abs(claimed - expected) <= tolerance \
            and not trap_hit:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(min(tolerance, 0.01), 0.000001),
        expected, traps)
    results.append(_issue(kind, claim, detail))


def _cdf(m: int, p: float, c: float) -> float:
    """P(X <= m) for integer m (0 when m < 1)."""
    if m < 1:
        return 0.0
    total = 0.0
    term = c * p  # P(X = 1)
    for k in range(1, m + 1):
        total += term
        if term < 1e-16:
            break
        term *= p * k / (k + 1)
    return min(total, 1.0)


def _prob(op, x, p, c):
    if op == "=":
        if not float(x).is_integer() or x < 1:
            return 0.0
        return c * p ** int(x) / int(x)
    if op in ("<=", "≤"):
        return _cdf(math.floor(x), p, c)
    if op == "<":
        return _cdf(math.ceil(x) - 1, p, c)
    if op in (">=", "≥"):
        return 1.0 - _cdf(math.ceil(x) - 1, p, c)
    return 1.0 - _cdf(math.floor(x), p, c)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    param_match = _PARAM_RE.search(sentence)
    if param_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    p = _num(param_match.group("value"))
    if not 0 < p < 1:
        return [_issue(
            "invalid_configuration", claim,
            f"p = {_fmt(p)} is impossible: a "
            "logarithmic distribution needs "
            "0 < p < 1, or -1/ln(1 - p) is not "
            "a positive normalising constant")]
    log_term = math.log(1 - p)
    c = -1.0 / log_term
    mean = c * p / (1 - p)
    variance = (-p * (log_term + p)
                / ((1 - p) ** 2 * log_term ** 2))
    sd = math.sqrt(variance)
    second = variance + mean ** 2

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, p, c)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        point = _prob("=", x, p, c)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a logarithmic variable takes each "
            "positive integer k with probability "
            "c p^k / k, c = -1/ln(1 - p), here "
            f"p = {_fmt(p)} and c = {_fmt(c)}",
            [(p ** int(x) / int(x)
              if op == "=" and x >= 1
              and float(x).is_integer() else None,
              "the unnormalised p^k / k quoted -- "
              "multiply by c = -1/ln(1 - p) = "
              f"{_fmt(c)} to get a probability"),
             (p if op == "=" and x == 1 else None,
              "p quoted -- P(X = 1) is c p, and "
              "the normaliser c = -1/ln(1 - p) "
              f"is {_fmt(c)}, not 1"),
             (0.0 if expected > 0 else None,
              "0 quoted -- every positive integer "
              "carries some logarithmic mass, so "
              "this event has positive probability"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event"),
             (expected - point
              if op in ("<=", "≤", ">=", "≥")
              else None,
              "the point mass at the boundary "
              "dropped -- <= and >= include "
              f"P(X = {_fmt(x)}) = {_fmt(point)}"),
             (expected + point
              if op in ("<", ">") else None,
              "the point mass at the boundary "
              "added -- < and > exclude "
              f"P(X = {_fmt(x)}) = {_fmt(point)}")],
            percent="%" in raw)
    # Every moment is finite for 0 < p < 1:
    # p^k decays exponentially, unlike Zipf.
    for match, kind, label, finite in (
            (mean_match, "wrong_mean", "mean", mean),
            (variance_match, "wrong_variance",
             "variance", variance),
            (sd_match, "wrong_standard_deviation",
             "standard deviation", sd)):
        if match is None:
            continue
        if match.group("infinite"):
            results.append(_issue(
                kind, claim,
                f"the {label} is not infinite: "
                f"p = {_fmt(p)} < 1, so p^k decays "
                "exponentially and every moment is "
                f"finite -- the logarithmic {label} "
                f"equals {_fmt(finite)}"))
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if kind in ("wrong_variance",
                    "wrong_standard_deviation") \
                and claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a {label} of {_fmt(claimed)} is "
                f"impossible: the {label} is "
                f"{_fmt(finite)}, never negative"))
            continue
        workings = {
            "wrong_mean": (
                "a logarithmic mean is "
                "-p / ((1 - p) ln(1 - p)), here "
                f"p = {_fmt(p)}"),
            "wrong_variance": (
                "a logarithmic variance is "
                "-p (ln(1 - p) + p) / "
                "((1 - p)^2 ln^2(1 - p)), here "
                f"p = {_fmt(p)}"),
            "wrong_standard_deviation": (
                "a logarithmic sd is the square "
                "root of -p (ln(1 - p) + p) / "
                "((1 - p)^2 ln^2(1 - p)), here "
                f"p = {_fmt(p)}"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite, claim, approx, workings,
            [(p / (1 - p)
              if kind == "wrong_mean" else None,
              "p/(1 - p) quoted as the mean -- "
              "that is the geometric failures "
              "mean; the logarithmic mean is "
              "-p / ((1 - p) ln(1 - p))"),
             (1.0 / (1 - p)
              if kind == "wrong_mean" else None,
              "1/(1 - p) quoted as the mean -- "
              "that is the geometric trials "
              "mean; the logarithmic mean is "
              "-p / ((1 - p) ln(1 - p))"),
             (c if kind == "wrong_mean" else None,
              "c = -1/ln(1 - p) quoted as the "
              "mean -- that is only the "
              "normalising constant; the mean "
              "is c p / (1 - p)"),
             (1.0 if kind == "wrong_mean" else None,
              "1 quoted as the mean -- that is "
              "the mode; the mean sits above it "
              "because of the right tail"),
             (mean if kind == "wrong_variance"
              else None,
              "the mean quoted as the variance "
              "-- mean equals variance is "
              "Poisson, not logarithmic"),
             (second
              if kind == "wrong_variance" else None,
              "E[X^2] quoted as the variance -- "
              "subtract mean^2 first"),
             (p * (1 - p)
              if kind == "wrong_variance" else None,
              "p(1 - p) quoted as the variance "
              "-- that is the Bernoulli "
              "variance"),
             (sd if kind == "wrong_variance" else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (math.sqrt(second)
              if kind == "wrong_standard_deviation"
              else None,
              "sqrt(E[X^2]) quoted as the sd -- "
              "subtract mean^2 before the "
              "square root"),
             (variance
              if kind == "wrong_standard_deviation"
              else None,
              "the variance quoted as the "
              "standard deviation -- the sd is "
              "its square root")])
    if median_match is not None:
        raw = median_match.group("value")
        claimed = _num(raw)
        below = _prob("<=", math.floor(claimed), p, c)
        above = _prob(">=", math.ceil(claimed), p, c)
        if below >= 0.5 - 1e-9 and above >= 0.5 - 1e-9:
            results.append({"kind": None, "claim": claim})
        else:
            med = 1
            while _cdf(med, p, c) < 0.5:
                med += 1
            _check(
                results, "wrong_median", "the median",
                raw, float(med), claim, approx,
                "a logarithmic median is any m with "
                "P(X <= m) >= 0.5 and "
                "P(X >= m) >= 0.5 -- here "
                f"P(X = 1) = {_fmt(c * p)}, so "
                f"the median is {med}",
                [(mean,
                  "the mean quoted as the median "
                  "-- the right tail pulls the "
                  "mean above the median"),
                 (float(med + 1),
                  "one past the median -- half "
                  "the mass is already reached "
                  f"at {med}")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if not claimed.is_integer():
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: the support is the "
                "positive integers, so the mode "
                "is a positive integer"))
        elif claimed == 1:
            results.append({"kind": None, "claim": claim})
        else:
            results.append(_issue(
                "wrong_mode", claim,
                f"the mode is 1, not {_fmt(claimed)}: "
                "c p^k / k decreases in k, so "
                "k = 1 carries the largest mass "
                f"c p = {_fmt(c * p)}"))
    return results


def extract_logarithmic(content: str) -> list[dict]:
    """Stated logarithmic claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_logarithmic(step.content)
        results.append({
            "step": step,
            "logarithmic_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def logarithmic(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong logarithmic maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in LOGARITHMIC_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "logarithmic_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["logarithmic_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["logarithmic_claims_checked"] += checked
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
                "logarithmic_claims_checked": checked,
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
        checked = agent["logarithmic_claims_checked"]
        by_agent.append({
            **agent, "logarithmic_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["logarithmic_error_rate"] is None,
        -(a["logarithmic_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_logarithmic_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_logarithmic_claims": steps_with_claims,
        "logarithmic_claims_checked": claims_checked,
        "logarithmic_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "logarithmic_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated logarithmic tail/point-"
            "probability, mean, variance, "
            "standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from p stated with "
            "them -- so a logarithmic "
            "distribution with p = 0.5 has "
            "P(X = 1) = c p = 0.7213 with "
            "c = -1/ln(1 - p) = 1.4427, mean "
            "1.4427, variance 0.804, median "
            "and mode 1, not P(X = 1) = p = "
            "0.5, the geometric mean "
            "p/(1 - p) = 1, or the "
            "unnormalised p^k / k as a "
            "probability -- multiply by c "
            "first. Conditional sentences are "
            "not parsed. The judge checks "
            "that numbers appear in evidence, "
            "never recomputes -1/ln(1 - p), "
            "so wrong logarithmic maths "
            "passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst step "
            "is exactly that case. Correct "
            "claims are counted, so the rate "
            "is null -- not zero -- when none "
            "was stated."),
    }
