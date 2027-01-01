"""Lindley audit: not just an exponential.

A Lindley variable has one parameter theta > 0,
support x > 0, density
theta^2/(1+theta) * (1+x) * exp(-theta*x) and
CDF 1 - exp(-theta*x)*(1 + theta*x/(1+theta)).
It is a mixture of an exponential(theta) (weight
theta/(1+theta)) and a Gamma(2, theta) (weight
1/(1+theta)), so every moment is larger than the
plain exponential's: mean (theta+2)/(theta*(theta+1))
(not 1/theta), variance from raw moments
E[X^k] = k!*(theta+k+1)/((1+theta)*theta^k),
median by bisection on the CDF (not ln2/theta),
mode (1-theta)/theta when theta < 1 and 0 when
theta >= 1, skewness from the first three raw
moments (not 2, the exponential skewness).
theta = 2: mean 0.6667 (not 0.5), variance
0.3889 (not 0.25), sd 0.6236 (not 0.5), median
0.4872 (not 0.3466), mode 0, skewness 1.7563,
P(X <= 1) = 0.7744 (not the exponential CDF
0.8647, not the Gamma(2, theta) CDF 0.5940),
density at 1 is 0.3609. Sentence must say Lindley
distribution/distributed/variable and state theta;
bare Lindley(2) and conditional not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

LINDLEY_KINDS = (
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
    r"\blindley[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_THETA_RES = (
    re.compile(
        rf"(?:parameter\s*)?(?:theta|θ)\s*"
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


def _cdf(x, theta):
    if x <= 0:
        return 0.0
    return 1.0 - math.exp(-theta * x) * (
        1.0 + theta * x / (1.0 + theta))


def _density(x, theta):
    if x < 0:
        return 0.0
    return (theta * theta / (1.0 + theta)
            * (1.0 + x) * math.exp(-theta * x))


def _prob(op, x, theta):
    if op == "=":
        return 0.0
    cdf = _cdf(x, theta)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _median(theta):
    lo, hi = 0.0, 60.0 / theta
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _cdf(mid, theta) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _raw_moment(k, theta):
    return (math.factorial(k) * (theta + k + 1.0)
            / ((1.0 + theta) * theta ** k))


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    theta_match = _param(sentence, _THETA_RES)
    if theta_match is None:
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
    theta = _num(theta_match.group("value"))
    if theta <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"theta = {_fmt(theta)} is impossible: "
            "a Lindley parameter theta must be "
            "positive")]
    m1 = _raw_moment(1, theta)
    m2 = _raw_moment(2, theta)
    m3 = _raw_moment(3, theta)
    mean = m1
    variance = m2 - mean * mean
    sd = math.sqrt(variance)
    median = _median(theta)
    mode = (1.0 - theta) / theta if theta < 1 else 0.0
    mu3 = m3 - 3.0 * mean * m2 + 2.0 * mean ** 3
    skewness = mu3 / variance ** 1.5
    params = f"theta = {_fmt(theta)}"

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, theta)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        exponential_cdf = (1.0 - math.exp(-theta * x)
                           if x > 0 else None)
        gamma_cdf = (1.0 - math.exp(-theta * x)
                     * (1.0 + theta * x)
                     if x > 0 else None)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a Lindley CDF is "
            "1 - exp(-theta*x)*(1 + theta*x/(1+theta)) "
            f"for x > 0, here {params}",
            [(_density(x, theta)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a Lindley variable "
              "is continuous, so P(X = x) = 0 at "
              "every point"),
             (exponential_cdf
              if op in ("<=", "≤", "<") else None,
              "the exponential CDF "
              "1 - exp(-theta*x) quoted -- a "
              "Lindley variable is a mixture of "
              "exponential(theta) and "
              "Gamma(2, theta), so its CDF is "
              "1 - exp(-theta*x)*"
              "(1 + theta*x/(1+theta))"),
             (gamma_cdf
              if op in ("<=", "≤", "<") else None,
              "the Gamma(2, theta) CDF "
              "1 - exp(-theta*x)*(1 + theta*x) "
              "quoted -- that is only the "
              "1/(1+theta) mixture component"),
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
            "a Lindley mean is "
            "(theta+2)/(theta*(theta+1)), "
            f"here {params}",
            [(1.0 / theta,
              "1/theta quoted as the mean -- "
              "1/theta is the exponential(theta) "
              "mean; the Gamma(2, theta) mixture "
              "component pulls the Lindley mean "
              "up to (theta+2)/(theta*(theta+1))"),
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
                "a Lindley variance comes from raw "
                "moments E[X^k] = "
                "k!*(theta+k+1)/((1+theta)*theta^k), "
                f"here {params}",
                [(1.0 / (theta * theta),
                  "1/theta^2 quoted as the "
                  "variance -- 1/theta^2 is the "
                  "exponential(theta) variance; "
                  "the Lindley variance is larger"),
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
                "a Lindley sd is the square root "
                "of its variance from raw moments "
                "E[X^k] = "
                "k!*(theta+k+1)/((1+theta)*theta^k), "
                f"here {params}",
                [(1.0 / theta,
                  "1/theta quoted as the sd -- "
                  "1/theta is the exponential(theta) "
                  "sd; the Lindley sd is larger"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, median, claim, approx,
            "a Lindley median solves "
            "1 - exp(-theta*x)*"
            "(1 + theta*x/(1+theta)) = 0.5 "
            f"(bisection), here {params}",
            [(math.log(2.0) / theta,
              "ln2/theta quoted as the median "
              "-- that is the exponential(theta) "
              "median; the Lindley median is "
              "larger"),
             (mean if mean != median else None,
              "the mean quoted as the median -- "
              "the right tail pulls the mean "
              "above the median"),
             (mode if mode != median else None,
              "the mode quoted as the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mode, claim, approx,
            "a Lindley mode is (1-theta)/theta "
            "when theta < 1 and 0 when "
            f"theta >= 1, here {params}",
            [(mean if mean != mode else None,
              "the mean quoted as the mode"),
             (median if median != mode else None,
              "the median quoted as the mode")])
    if skewness_match is not None:
        raw = skewness_match.group("value")
        _check(
            results, "wrong_skewness", "the skewness",
            raw, skewness, claim, approx,
            "a Lindley skewness comes from the "
            "first three raw moments "
            "E[X^k] = "
            "k!*(theta+k+1)/((1+theta)*theta^k), "
            f"here {params}",
            [(2.0,
              "2 quoted as the skewness -- "
              "2 is the exponential skewness; "
              "the Lindley skewness is smaller"),
             (0.0,
              "zero skewness quoted -- a "
              "Lindley variable is right-skewed, "
              "never symmetric")])
    return results


def extract_lindley(content: str) -> list[dict]:
    """Stated Lindley claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_lindley(step.content)
        results.append({
            "step": step,
            "lindley_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def lindley(traces, *,
            agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong Lindley maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in LINDLEY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "lindley_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["lindley_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["lindley_claims_checked"] += checked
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
                "lindley_claims_checked": checked,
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
        checked = agent["lindley_claims_checked"]
        by_agent.append({
            **agent, "lindley_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["lindley_error_rate"] is None,
        -(a["lindley_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_lindley_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_lindley_claims": steps_with_claims,
        "lindley_claims_checked": claims_checked,
        "lindley_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "lindley_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Lindley probability, mean, "
            "variance, standard-deviation, median, "
            "mode and skewness claims in output "
            "steps are recomputed from theta "
            "stated with them -- theta = 2 has "
            "mean 0.6667, median 0.4872, mode 0, "
            "variance 0.3889, sd 0.6236, "
            "skewness 1.7563, P(X <= 1) = 0.7744 "
            "and P(X > 1) = 0.2256, not 1/theta "
            "= 0.5 as the mean or sd, 1/theta^2 "
            "= 0.25 as the variance, ln2/theta "
            "= 0.3466 as the median, 2 as the "
            "skewness or the exponential or "
            "Gamma(2, theta) CDF however "
            "grounded. Conditional sentences are "
            "not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes the Lindley CDF "
            "1 - exp(-theta*x)*"
            "(1 + theta*x/(1+theta)), so wrong "
            "Lindley maths passes judging "
            "whenever its numbers are grounded "
            "-- judge_passed=true on a worst "
            "step is exactly that case. Correct "
            "claims are counted, so the rate is "
            "null -- not zero -- when none was "
            "stated."),
    }
