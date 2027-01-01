"""Rayleigh audit: the mean is sigma*sqrt(pi/2), not sigma.

A Rayleigh variable with scale sigma lives on
[0, infinity): CDF 1 - exp(-x^2 / (2 sigma^2)) and
density (x / sigma^2) exp(-x^2 / (2 sigma^2)) for
x >= 0, else 0 -- it is the magnitude of a 2-D
Gaussian vector whose components each have sd
sigma. Its centre measures split apart: mode =
sigma, median = sigma*sqrt(2 ln 2) = 1.1774 sigma,
mean = sigma*sqrt(pi/2) = 1.2533 sigma, variance =
((4 - pi) / 2) sigma^2 = 0.4292 sigma^2, sd =
0.6551 sigma. "Rayleigh distribution with scale
sigma = 2, so the mean is 2" passes judging
whenever 2 is grounded, even though 2 is the mode:
the mean is 2.5066, the median 2.3548, the
variance 1.7168 (not sigma^2 = 4), the sd 1.3103,
P(X <= 2) = 1 - exp(-1/2) = 0.3935 (not 0.5 --
sigma is not the median), f(2) = 0.3033, and
quoting that density as P(X = 2) confuses a
density with a point probability (always 0).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from sigma
stated in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(sigma <= 0, probability outside [0, 1],
negative variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "rayleigh distribution"/"rayleigh-distributed"
(etc.) and state the scale with the claim -- a bare
Rayleigh(a) pair is not parsed, because some texts
parameterise by sigma^2 instead of sigma, and
shifted/generalised forms are not distinguished;
conditional sentences are not parsed. "About"
widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

RAYLEIGH_KINDS = (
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
    r"memoryless|given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"(?<!inverse )(?<!inverse-)"
    r"rayleigh[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_SIGMA_RES = (
    re.compile(
        rf"scale\s*(?:sigma|σ)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bsigma\b|σ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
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


def _cdf(x, sigma):
    if x < 0:
        return 0.0
    return 1.0 - math.exp(-(x * x) / (2.0 * sigma * sigma))


def _density(x, sigma):
    if x < 0:
        return 0.0
    return (x / (sigma * sigma)
            * math.exp(-(x * x) / (2.0 * sigma * sigma)))


def _mean(sigma):
    return sigma * math.sqrt(math.pi / 2.0)


def _variance(sigma):
    return (4.0 - math.pi) / 2.0 * sigma * sigma


def _median(sigma):
    return sigma * math.sqrt(2.0 * math.log(2.0))


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    sigma_match = _first(_SIGMA_RES, sentence)
    if sigma_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    density_matches = [
        m for pat in _DENSITY_RES
        for m in pat.finditer(sentence)]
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
    sigma = _num(sigma_match.group("value"))
    if sigma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"sigma = {_fmt(sigma)} is impossible: "
            "sigma is the scale and must be positive")]

    for m in px_matches:
        op, raw_x, raw = (m.group("op"), m.group("x"),
                          m.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        if op == "=":
            expected = 0.0
        elif op in ("<=", "≤", "<"):
            expected = _cdf(x, sigma)
        else:
            expected = 1.0 - _cdf(x, sigma)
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
            f"Rayleigh distribution with sigma = "
            f"{_fmt(sigma)}: P(X <= x) = "
            "1 - exp(-x^2 / (2 sigma^2)) for x >= 0 "
            "(0 below 0 -- the support starts at 0), "
            "so P(X <= sigma) = 1 - exp(-1/2) = "
            "0.3935, not 0.5",
            [(_density(x, sigma) if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - sigma) < 1e-9 and op != "="
              else None,
              "0.5 quoted at x = sigma -- sigma is "
              "the mode, not the median; only 39.35% "
              "of the mass lies below sigma and the "
              "median is 1.1774 sigma"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the survival exp(-x^2 / (2 sigma^2)) "
              "and the CDF 1 - exp(-x^2 / (2 sigma^2)) "
              "sum to 1")],
            percent="%" in raw)
    for m in density_matches:
        x, raw = _num(m.group("x")), m.group("value")
        label = f"the density f({_fmt(x)})"
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a density of {_fmt(_num(raw))} is "
                "impossible: densities are never negative "
                f"(here {label} = "
                f"{_fmt(_density(x, sigma))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, sigma), claim, approx,
            "a Rayleigh density is "
            "(x / sigma^2) exp(-x^2 / (2 sigma^2)) "
            "for x >= 0 (0 below 0 and at x = 0), "
            "peaking at x = sigma",
            [(_cdf(x, sigma),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (1.0 / sigma if abs(x - sigma) < 1e-9
              else None,
              "1 / sigma quoted as the density at the "
              "mode -- f(sigma) = exp(-1/2) / sigma, "
              "not 1 / sigma")])
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), _mean(sigma),
            claim, approx,
            "a Rayleigh mean is sigma*sqrt(pi/2) = "
            "1.2533 sigma: the right tail pulls the "
            "mean above the mode sigma",
            [(sigma,
              "sigma quoted as the mean -- sigma is "
              "the mode; the mean is "
              "sigma*sqrt(pi/2)"),
             (_median(sigma),
              "the median sigma*sqrt(2 ln 2) quoted "
              "as the mean -- mode < median < mean "
              "for this right-skewed distribution")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                "negative"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, _variance(sigma), claim, approx,
                "a Rayleigh variance is "
                "((4 - pi) / 2) sigma^2 = "
                "0.4292 sigma^2",
                [(sigma * sigma,
                  "sigma^2 quoted as the variance -- "
                  "sigma^2 is the variance of each "
                  "underlying Gaussian component; the "
                  "magnitude's variance is "
                  "((4 - pi) / 2) sigma^2"),
                 (math.sqrt(_variance(sigma)),
                  "the sd quoted as the variance -- "
                  "square it to get the variance")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "standard deviations are never "
                "negative"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw,
                math.sqrt(_variance(sigma)), claim, approx,
                "a Rayleigh sd is "
                "sigma*sqrt((4 - pi) / 2) = 0.6551 sigma",
                [(sigma,
                  "sigma quoted as the sd -- sigma is "
                  "the scale/mode (and each Gaussian "
                  "component's sd); the magnitude's sd "
                  "is 0.6551 sigma"),
                 (_variance(sigma),
                  "the variance quoted as the sd -- "
                  "take its square root")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), _median(sigma),
            claim, approx,
            "a Rayleigh median is sigma*sqrt(2 ln 2) "
            "= 1.1774 sigma: half the mass lies "
            "above it, and none below 0",
            [(sigma,
              "sigma quoted as the median -- sigma is "
              "the mode, with only 39.35% of the mass "
              "below it; the median is "
              "sigma*sqrt(2 ln 2)"),
             (_mean(sigma),
              "the mean sigma*sqrt(pi/2) quoted as "
              "the median -- mode < median < mean "
              "for this right-skewed distribution")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), sigma, claim,
            approx,
            "a Rayleigh density peaks at x = sigma, "
            "where f(sigma) = exp(-1/2) / sigma; "
            "the density at 0 is 0",
            [(_mean(sigma),
              "the mean sigma*sqrt(pi/2) quoted as "
              "the mode -- the density peaks at "
              "sigma; the right tail pulls the mean "
              "right of the peak"),
             (0.0,
              "0 quoted as the mode -- the support "
              "starts at 0 but the density there is "
              "0; it peaks at sigma")])
    return results


def extract_rayleigh(content: str) -> list[dict]:
    """Stated Rayleigh-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_rayleigh(step.content)
        results.append({
            "step": step,
            "rayleigh_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def rayleigh(traces, *,
             agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong Rayleigh maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in RAYLEIGH_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "rayleigh_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["rayleigh_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["rayleigh_claims_checked"] += checked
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
                "rayleigh_claims_checked": checked,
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
        checked = agent["rayleigh_claims_checked"]
        by_agent.append({
            **agent, "rayleigh_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["rayleigh_error_rate"] is None,
        -(a["rayleigh_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_rayleigh_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_rayleigh_claims": steps_with_claims,
        "rayleigh_claims_checked": claims_checked,
        "rayleigh_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "rayleigh_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Rayleigh tail/point-probability, "
            "density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from sigma stated with them -- so a "
            "Rayleigh distribution with sigma = 2 "
            "has mode sigma = 2, median "
            "sigma*sqrt(2 ln 2) = 2.3548, mean "
            "sigma*sqrt(pi/2) = 2.5066, variance "
            "((4 - pi) / 2) sigma^2 = 1.7168, sd "
            "1.3103, P(X <= 2) = 0.3935 and "
            "f(2) = 0.3033, not mean sigma = 2 "
            "(that is the mode), P(X <= sigma) = "
            "0.5, or variance sigma^2 = 4. A bare "
            "Rayleigh(a) pair is not parsed, "
            "because some texts parameterise by "
            "sigma^2, and shifted/generalised "
            "forms are not distinguished; "
            "conditional sentences are not parsed. "
            "The judge checks that numbers appear "
            "in evidence, never recomputes "
            "1 - exp(-x^2 / (2 sigma^2)) or "
            "sigma*sqrt(pi/2), so wrong Rayleigh "
            "maths passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims "
            "are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
