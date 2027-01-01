"""Gompertz audit: hazard grows, not constant.

Parameterization used here, stated explicitly
because sources differ: shape a > 0, rate
b > 0, support x >= 0, density
f(x) = b*exp(a*x)*exp(-(b/a)*(exp(a*x)-1)),
CDF F(x) = 1 - exp(-(b/a)*(exp(a*x)-1)).
The hazard b*exp(a*x) grows with x, so it is
not the exponential(rate b) it collapses to as
a -> 0: mean is not 1/b, variance is not
1/b^2, sd is not 1/b, median
(1/a)*ln(1 + (a/b)*ln2) is not ln2/b, mode
(1/a)*ln(a/b) when a > b (else 0) is not
always 0, skewness is not 2. Mean, variance
and skewness have no elementary closed form
(mean = exp(b/a)/a * E1(b/a)); here the raw
moments are integrated numerically (adaptive
Simpson on the density) -- verified against
that closed form and mass 1. Shape a = 1,
rate b = 0.5: mean 0.9229 (not 1/b = 2),
variance 0.3296 (not 1/b^2 = 4), sd 0.5741
(not 1/b = 2), median 0.8697 (not ln2/b =
1.3863), mode 0.6931 (not 0), skewness
0.4342 (not 2), P(X <= 1) = 0.5765 (not the
exponential CDF 1 - exp(-b*x) = 0.3935),
density at 1 is 0.5756. Sentence must say
Gompertz distribution/distributed/variable
and state both shape a and rate b (the words
shape/rate required -- bare a = .. / b = ..
are ambiguous); bare Gompertz(1, 0.5) and
conditional not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

GOMPERTZ_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_median", "wrong_mode",
    "wrong_skewness", "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bgompertz[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_A_RES = (
    re.compile(
        rf"\bshape\s+(?:parameter\s+)?a\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bshape\s+parameter\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_B_RES = (
    re.compile(
        rf"\brate\s+(?:parameter\s+)?b\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\brate\s+parameter\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)

_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*\+?"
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
_MODE_RE = re.compile(
    r"\bmode\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_SKEWNESS_RE = re.compile(
    r"\bskewness\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _param(sentence, patterns):
    for pattern in patterns:
        match = pattern.search(sentence)
        if match is not None:
            return match
    return None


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
    if not approx and kind == "wrong_probability":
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


def _cdf(x, a, b):
    if x <= 0:
        return 0.0
    if a * x > 700.0:
        return 1.0
    return 1.0 - math.exp(
        -(b / a) * (math.exp(a * x) - 1.0))


def _density(x, a, b):
    if x < 0 or a * x > 700.0:
        return 0.0
    return (b * math.exp(a * x)
            * math.exp(-(b / a) * (math.exp(a * x) - 1.0)))


def _prob(op, x, a, b):
    if op == "=":
        return 0.0
    cdf = _cdf(x, a, b)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _simpson(func, lo, hi, eps=1e-12, depth=30):
    def panel(p, q):
        return (q - p) / 6.0 * (
            func(p) + 4.0 * func((p + q) / 2.0)
            + func(q))

    def recurse(p, q, tol, whole, left_depth):
        mid = (p + q) / 2.0
        left, right = panel(p, mid), panel(mid, q)
        if left_depth <= 0 or abs(
                left + right - whole) <= 15.0 * tol:
            return (left + right
                    + (left + right - whole) / 15.0)
        return (recurse(p, mid, tol / 2.0, left,
                        left_depth - 1)
                + recurse(mid, q, tol / 2.0, right,
                          left_depth - 1))

    return recurse(lo, hi, eps, panel(lo, hi), depth)


@lru_cache(maxsize=128)
def _raw_moments(a, b):
    # Upper limit where survival is exp(-40): the
    # truncated tail cannot move any moment at the
    # precision claims are stated to.
    xmax = math.log(1.0 + 40.0 * a / b) / a
    return tuple(
        _simpson(
            lambda x, k=k: x ** k * _density(x, a, b),
            0.0, xmax)
        for k in (1, 2, 3))


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    a_match = _param(sentence, _A_RES)
    b_match = _param(sentence, _B_RES)
    if a_match is None or b_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    skewness_match = _SKEWNESS_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None
            and skewness_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    a = _num(a_match.group("value"))
    b = _num(b_match.group("value"))
    if a <= 0 or b <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"shape a = {_fmt(a)}, rate b = "
            f"{_fmt(b)} is impossible: a Gompertz "
            "shape a and rate b must both be "
            "positive")]
    m1, m2, m3 = _raw_moments(a, b)
    mean = m1
    variance = m2 - mean * mean
    sd = math.sqrt(variance)
    median = (math.log(1.0 + (a / b) * math.log(2.0))
              / a)
    mode = math.log(a / b) / a if a > b else 0.0
    mu3 = m3 - 3.0 * mean * m2 + 2.0 * mean ** 3
    skewness = mu3 / variance ** 1.5
    params = f"shape a = {_fmt(a)}, rate b = {_fmt(b)}"

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, a, b)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        exponential_cdf = (1.0 - math.exp(-b * x)
                           if x > 0 else None)
        exponential_survival = (math.exp(-b * x)
                                if x > 0 else None)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a Gompertz CDF is "
            "1 - exp(-(b/a)*(exp(a*x)-1)) "
            f"for x >= 0, here {params}",
            [(_density(x, a, b)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a Gompertz variable "
              "is continuous, so P(X = x) = 0 at "
              "every point"),
             (exponential_cdf
              if op in ("<=", "≤", "<") else None,
              "the exponential CDF "
              "1 - exp(-b*x) quoted -- that is "
              "only the a -> 0 limit; the "
              "Gompertz hazard b*exp(a*x) grows "
              "with x, so its CDF is "
              "1 - exp(-(b/a)*(exp(a*x)-1))"),
             (exponential_survival
              if op in (">=", "≥", ">") else None,
              "the exponential survival "
              "exp(-b*x) quoted -- that is only "
              "the a -> 0 limit; the Gompertz "
              "survival is "
              "exp(-(b/a)*(exp(a*x)-1))"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        _check(
            results, "wrong_mean", "the mean",
            raw, mean, claim, approx,
            "a Gompertz mean is exp(b/a)/a * "
            "E1(b/a) (raw moments integrated "
            f"numerically here), here {params}",
            [(1.0 / b,
              "1/b quoted as the mean -- 1/b is "
              "the exponential(rate b) mean, the "
              "a -> 0 limit; the growing hazard "
              "b*exp(a*x) pulls the Gompertz "
              "mean below 1/b"),
             (mode if mode != mean else None,
              "the mode quoted as the mean"),
             (median if median != mean else None,
              "the median quoted as the mean")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variance is never "
                "negative"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "a Gompertz variance comes from "
                "raw moments integrated "
                "numerically on the density "
                "b*exp(a*x)*exp(-(b/a)*"
                f"(exp(a*x)-1)), here {params}",
                [(1.0 / (b * b),
                  "1/b^2 quoted as the variance "
                  "-- 1/b^2 is the "
                  "exponential(rate b) variance, "
                  "the a -> 0 limit; the Gompertz "
                  "variance is smaller"),
                 (sd,
                  "the standard deviation quoted "
                  "as the variance -- square it")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "it is never negative"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation",
                raw, sd, claim, approx,
                "a Gompertz sd is the square root "
                "of its variance from raw moments "
                "integrated numerically on the "
                f"density, here {params}",
                [(1.0 / b,
                  "1/b quoted as the sd -- 1/b is "
                  "the exponential(rate b) sd, "
                  "the a -> 0 limit; the Gompertz "
                  "sd is smaller"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, median, claim, approx,
            "a Gompertz median is "
            "(1/a)*ln(1 + (a/b)*ln2), "
            f"here {params}",
            [(math.log(2.0) / b,
              "ln2/b quoted as the median -- "
              "that is the exponential(rate b) "
              "median, the a -> 0 limit; the "
              "Gompertz median is "
              "(1/a)*ln(1 + (a/b)*ln2)"),
             (mean if mean != median else None,
              "the mean quoted as the median"),
             (mode if mode != median else None,
              "the mode quoted as the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mode, claim, approx,
            "a Gompertz mode is (1/a)*ln(a/b) "
            "when a > b and 0 when a <= b, "
            f"here {params}",
            [(0.0 if a > b else None,
              "zero quoted as the mode -- with "
              "a > b the density rises from x = 0 "
              "to its peak at (1/a)*ln(a/b), so "
              "the mode is interior, not 0"),
             (math.log(a / b)
              if a > b and a != 1 else None,
              "ln(a/b) quoted as the mode -- "
              "the 1/a factor is missing; the "
              "mode is (1/a)*ln(a/b)"),
             (mean if mean != mode else None,
              "the mean quoted as the mode"),
             (median if median != mode else None,
              "the median quoted as the mode")])
    if skewness_match is not None:
        raw = skewness_match.group("value")
        _check(
            results, "wrong_skewness", "the skewness",
            raw, skewness, claim, approx,
            "a Gompertz skewness comes from "
            "the first three raw moments "
            "integrated numerically on the "
            f"density, here {params}",
            [(2.0,
              "2 quoted as the skewness -- "
              "2 is the exponential skewness, "
              "the a -> 0 limit; the growing "
              "hazard makes the Gompertz "
              "skewness smaller"),
             (0.0,
              "zero skewness quoted -- a "
              "Gompertz variable is right-skewed, "
              "never symmetric")])
    return results


def extract_gompertz(content: str) -> list[dict]:
    """Stated Gompertz claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_gompertz(step.content)
        results.append({
            "step": step,
            "gompertz_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def gompertz(traces, *,
             agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong Gompertz maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in GOMPERTZ_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "gompertz_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["gompertz_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["gompertz_claims_checked"] += checked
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
                "gompertz_claims_checked": checked,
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
        checked = agent["gompertz_claims_checked"]
        by_agent.append({
            **agent, "gompertz_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["gompertz_error_rate"] is None,
        -(a["gompertz_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_gompertz_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_gompertz_claims": steps_with_claims,
        "gompertz_claims_checked": claims_checked,
        "gompertz_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "gompertz_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Gompertz probability, mean, "
            "variance, standard-deviation, median, "
            "mode and skewness claims in output "
            "steps are recomputed from shape a "
            "and rate b stated with them "
            "(parameterization: density "
            "b*exp(a*x)*exp(-(b/a)*(exp(a*x)-1)), "
            "CDF 1 - exp(-(b/a)*(exp(a*x)-1)), "
            "x >= 0) -- shape a = 1, rate b = 0.5 "
            "has mean 0.9229, median 0.8697, "
            "mode 0.6931, variance 0.3296, sd "
            "0.5741, skewness 0.4342, "
            "P(X <= 1) = 0.5765 and P(X > 1) = "
            "0.4235, not 1/b = 2 as the mean or "
            "sd, 1/b^2 = 4 as the variance, "
            "ln2/b = 1.3863 as the median, 0 as "
            "the mode, 2 as the skewness or the "
            "exponential(rate b) CDF -- only the "
            "a -> 0 limit -- however grounded. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes the Gompertz CDF "
            "1 - exp(-(b/a)*(exp(a*x)-1)), so "
            "wrong Gompertz maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on a "
            "worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when "
            "none was stated."),
    }
