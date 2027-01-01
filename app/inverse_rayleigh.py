"""Inverse Rayleigh audit: reciprocal, heavy tail.

Parameterization used here, stated explicitly
because sources differ: scale sigma > 0, support
x > 0, density f(x) = (2 sigma^2 / x^3)
exp(-sigma^2 / x^2), CDF F(x) = exp(-sigma^2/x^2),
survival 1 - exp(-sigma^2/x^2). It is 1/Y for a
Rayleigh Y only up to the scale convention, and
its right tail decays like 2 sigma^2 / x^3, so
E[X^2] diverges: the mean sigma*sqrt(pi) exists,
but variance, sd and skewness do not -- any
finite variance/sd/skewness claim is impossible.
Median sigma/sqrt(ln 2), mode sigma*sqrt(2/3).
Scale sigma = 1: mean 1.7725 (not the Rayleigh
mean sqrt(pi/2) = 1.2533), median 1.2011 (not
the Rayleigh median sqrt(2 ln 2) = 1.1774),
mode 0.8165 (not sigma = 1, the Rayleigh mode),
P(X <= 2) = 0.7788 (not the Rayleigh CDF
1-exp(-2) = 0.8647), P(X > 2) = 0.2212, density
at 2 is 0.1947. Scale sigma = 2: mean 3.5449,
median 2.4022, mode 1.6330, P(X <= 2) = 0.3679.
Sentence must say inverse Rayleigh
distribution/distributed/variable and state the
scale sigma; bare InverseRayleigh(1), plain
Rayleigh and conditional not parsed. "About"
widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

INVERSE_RAYLEIGH_KINDS = (
    "wrong_probability", "wrong_mean",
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
    r"\binverse[-\s]*rayleigh[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_SIGMA_RES = (
    re.compile(
        rf"\bscale\s+(?:parameter\s+)?(?:sigma|σ)\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bscale\s+parameter\s*"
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


def _cdf(x, sigma):
    if x <= 0:
        return 0.0
    return math.exp(-(sigma * sigma) / (x * x))


def _density(x, sigma):
    if x <= 0:
        return 0.0
    return (2.0 * sigma * sigma / x ** 3
            * math.exp(-(sigma * sigma) / (x * x)))


def _prob(op, x, sigma):
    if op == "=":
        return 0.0
    cdf = _cdf(x, sigma)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    sigma_match = _param(sentence, _SIGMA_RES)
    if sigma_match is None:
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
    sigma = _num(sigma_match.group("value"))
    if sigma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"scale sigma = {_fmt(sigma)} is "
            "impossible: an inverse Rayleigh "
            "scale sigma must be positive")]
    mean = sigma * math.sqrt(math.pi)
    median = sigma / math.sqrt(math.log(2.0))
    mode = sigma * math.sqrt(2.0 / 3.0)
    # Plain Rayleigh values with the same sigma.
    r_mean = sigma * math.sqrt(math.pi / 2.0)
    r_median = sigma * math.sqrt(2.0 * math.log(2.0))
    params = f"scale sigma = {_fmt(sigma)}"

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, sigma)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        rayleigh_cdf = (1.0 - math.exp(
            -(x * x) / (2.0 * sigma * sigma))
            if x > 0 else 0.0)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "an inverse Rayleigh CDF is "
            "exp(-sigma^2/x^2) for x > 0, "
            f"here {params}",
            [(_density(x, sigma)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- an inverse "
              "Rayleigh variable is continuous, "
              "so P(X = x) = 0 at every point"),
             (rayleigh_cdf
              if op in ("<=", "≤", "<") else None,
              "the plain Rayleigh CDF "
              "1-exp(-x^2/(2 sigma^2)) quoted -- "
              "the inverse Rayleigh CDF is "
              "exp(-sigma^2/x^2)"),
             (1.0 - rayleigh_cdf
              if op in (">=", "≥", ">") else None,
              "the plain Rayleigh survival "
              "exp(-x^2/(2 sigma^2)) quoted -- "
              "the inverse Rayleigh survival is "
              "1-exp(-sigma^2/x^2)"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), mean, claim,
            approx,
            "an inverse Rayleigh mean is "
            f"sigma*sqrt(pi), here {params}",
            [(r_mean,
              "the plain Rayleigh mean "
              "sigma*sqrt(pi/2) quoted as the "
              "mean -- the inverse Rayleigh "
              "mean is sigma*sqrt(pi), larger "
              "by a factor sqrt(2)"),
             (median if median != mean else None,
              "the median quoted as the mean"),
             (mode,
              "the mode quoted as the mean"),
             (sigma if sigma != mean else None,
              "the scale sigma quoted as the "
              "mean -- the mean is sigma*sqrt(pi)")])
    for match, label in (
            (variance_match, "variance"),
            (sd_match, "standard deviation"),
            (skewness_match, "skewness")):
        if match is not None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite {label} of "
                f"{_fmt(_num(match.group('value')))} "
                "is impossible: an inverse "
                "Rayleigh right tail decays like "
                "2 sigma^2/x^3, so E[X^2] diverges "
                f"and the {label} does not exist, "
                f"here {params} -- the mean, "
                "median and mode still do"))
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), median, claim,
            approx,
            "an inverse Rayleigh median is "
            f"sigma/sqrt(ln 2), here {params}",
            [(r_median,
              "the plain Rayleigh median "
              "sigma*sqrt(2 ln 2) quoted as "
              "the median -- the inverse "
              "Rayleigh median is "
              "sigma/sqrt(ln 2)"),
             (mean if mean != median else None,
              "the mean quoted as the median"),
             (mode,
              "the mode quoted as the median")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), mode, claim,
            approx,
            "an inverse Rayleigh mode is "
            f"sigma*sqrt(2/3), here {params}",
            [(sigma,
              "the scale sigma quoted as the "
              "mode -- that is the plain "
              "Rayleigh mode; the inverse "
              "Rayleigh mode is sigma*sqrt(2/3)"),
             (mean,
              "the mean quoted as the mode"),
             (median,
              "the median quoted as the mode")])
    return results


def extract_inverse_rayleigh(content: str) -> list[dict]:
    """Stated inverse Rayleigh claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_inverse_rayleigh(step.content)
        results.append({
            "step": step,
            "inverse_rayleigh_claims_checked":
                len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def inverse_rayleigh(traces, *,
                     agent_name: str | None = None,
                     tag: str | None = None,
                     limit: int = 10) -> dict:
    """Audit output steps for wrong inverse Rayleigh maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in INVERSE_RAYLEIGH_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "inverse_rayleigh_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "inverse_rayleigh_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["inverse_rayleigh_claims_checked"] \
                    += checked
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
                "inverse_rayleigh_claims_checked":
                    checked,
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
        checked = agent["inverse_rayleigh_claims_checked"]
        by_agent.append({
            **agent, "inverse_rayleigh_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["inverse_rayleigh_error_rate"] is None,
        -(a["inverse_rayleigh_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_inverse_rayleigh_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_inverse_rayleigh_claims":
            steps_with_claims,
        "inverse_rayleigh_claims_checked":
            claims_checked,
        "inverse_rayleigh_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "inverse_rayleigh_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated inverse Rayleigh probability, "
            "mean, median and mode claims in "
            "output steps are recomputed from "
            "scale sigma stated with them "
            "(parameterization: density "
            "(2 sigma^2/x^3) exp(-sigma^2/x^2), "
            "CDF exp(-sigma^2/x^2), x > 0) -- "
            "scale sigma = 1 has mean 1.7725, "
            "median 1.2011, mode 0.8165, "
            "P(X <= 2) = 0.7788 and "
            "P(X > 2) = 0.2212, not the plain "
            "Rayleigh mean 1.2533, median "
            "1.1774, mode 1 or CDF 0.8647, and "
            "no finite variance, sd or skewness "
            "at any sigma, however grounded -- "
            "the right tail decays like "
            "2 sigma^2/x^3, so E[X^2] diverges. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes the inverse Rayleigh CDF "
            "exp(-sigma^2/x^2), so wrong inverse "
            "Rayleigh maths passes judging "
            "whenever its numbers are grounded "
            "-- judge_passed=true on a worst "
            "step is exactly that case. Correct "
            "claims are counted, so the rate is "
            "null -- not zero -- when none was "
            "stated."),
    }
