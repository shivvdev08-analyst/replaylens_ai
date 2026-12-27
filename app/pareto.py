"""Pareto audit: the mean is alpha*x_m/(alpha-1), not x_m.

A (Type I) Pareto variable with scale/minimum x_m
and shape alpha lives on [x_m, infinity): CDF
1 - (x_m / x)^alpha and density
alpha * x_m^alpha / x^(alpha+1) for x >= x_m, else
0. Its centre measures split apart: mode = x_m,
median = x_m * 2^(1/alpha), mean =
alpha*x_m/(alpha-1) -- finite only when alpha > 1 --
and variance = alpha*x_m^2/((alpha-1)^2 (alpha-2)),
finite only when alpha > 2. "Pareto distribution
with scale x_m = 2, shape alpha = 3, so the mean
is 2" passes judging whenever 2 is grounded, even
though 2 is the mode/minimum: the mean is 3, the
median 2.5198, the variance 3 (not x_m^2 = 4), the
sd 1.7321, P(X <= 4) = 1 - (2/4)^3 = 0.875 (not
the survival 0.125), f(2) = alpha/x_m = 1.5, and
quoting that density as P(X = 2) confuses a density
with a point probability (always 0). A finite mean
claimed for alpha <= 1, or a finite variance/sd for
alpha <= 2, is likewise wrong: those moments do not
exist (infinite), however grounded the number is.

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from x_m and
alpha stated in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(x_m <= 0, alpha <= 0, probability outside [0, 1],
negative variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "pareto distribution"/"pareto-distributed"
(etc.) and state scale/minimum plus shape with the
claim -- a bare Pareto(a, b) pair is not parsed,
because texts disagree on parameter order, and
generalised/Lomax (Pareto II) forms are not
distinguished; conditional sentences are not
parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

PARETO_KINDS = (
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
    r"pareto[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_XM_RES = (
    re.compile(
        rf"(?:scale|minimum|min)\s*"
        rf"(?:x_m|xm|x_min)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bx_m\b|\bxm\b|\bx_min\b)\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_ALPHA_RES = (
    re.compile(
        rf"shape\s*(?:alpha|α)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\balpha\b|α)\s*(?:is|=|:)\s*"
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


def _cdf(x, xm, alpha):
    if x < xm:
        return 0.0
    return 1.0 - (xm / x) ** alpha


def _density(x, xm, alpha):
    if x < xm:
        return 0.0
    return alpha * xm ** alpha / x ** (alpha + 1.0)


def _mean(xm, alpha):
    return alpha * xm / (alpha - 1.0)


def _variance(xm, alpha):
    return (alpha * xm * xm
            / ((alpha - 1.0) ** 2 * (alpha - 2.0)))


def _median(xm, alpha):
    return xm * 2.0 ** (1.0 / alpha)


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    xm_match = _first(_XM_RES, sentence)
    alpha_match = _first(_ALPHA_RES, sentence)
    if xm_match is None or alpha_match is None:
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
    xm = _num(xm_match.group("value"))
    alpha = _num(alpha_match.group("value"))
    if xm <= 0 or alpha <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"x_m = {_fmt(xm)}, alpha = {_fmt(alpha)} "
            "is impossible: x_m is the scale/minimum "
            "and alpha the shape, both must be "
            "positive")]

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
            expected = _cdf(x, xm, alpha)
        else:
            expected = 1.0 - _cdf(x, xm, alpha)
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
            f"Pareto distribution with x_m = "
            f"{_fmt(xm)}, alpha = {_fmt(alpha)}: "
            "P(X <= x) = 1 - (x_m / x)^alpha for "
            "x >= x_m (0 below x_m -- the support "
            "starts at x_m), so P(X <= x_m) = 0",
            [(_density(x, xm, alpha) if op == "="
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the survival (x_m / x)^alpha and the "
              "CDF 1 - (x_m / x)^alpha sum to 1")],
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
                f"{_fmt(_density(x, xm, alpha))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, xm, alpha), claim, approx,
            "a Pareto density is "
            "alpha * x_m^alpha / x^(alpha+1) for "
            "x >= x_m (0 below x_m), peaking at "
            "alpha / x_m at x = x_m",
            [(_cdf(x, xm, alpha),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (alpha / x if x > 0 else None,
              "alpha / x quoted as the density -- "
              "that equals f(x) only at x = x_m; "
              "the density falls as "
              "alpha * x_m^alpha / x^(alpha+1)")])
    if mean_match is not None:
        raw = mean_match.group("value")
        if alpha <= 1:
            results.append(_issue(
                "wrong_mean", claim,
                f"the mean does not exist (infinite), "
                f"not {_fmt(_num(raw))} (a Pareto mean "
                "alpha*x_m/(alpha-1) is finite only "
                "for alpha > 1; with alpha <= 1 the "
                "heavy tail pulls the mean to "
                "infinity, however large the sample)"))
        else:
            _check(
                results, "wrong_mean", "the mean", raw,
                _mean(xm, alpha), claim, approx,
                "a Pareto mean is alpha*x_m/(alpha-1): "
                "the heavy right tail pulls the mean "
                "above the minimum x_m",
                [(xm,
                  "x_m quoted as the mean -- x_m is "
                  "the mode/minimum; the mean is "
                  "alpha*x_m/(alpha-1)"),
                 (_median(xm, alpha),
                  "the median x_m * 2^(1/alpha) quoted "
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
        elif alpha <= 2:
            results.append(_issue(
                "wrong_variance", claim,
                f"the variance does not exist "
                f"(infinite), not {_fmt(_num(raw))} "
                "(a Pareto variance "
                "alpha*x_m^2/((alpha-1)^2 (alpha-2)) "
                "is finite only for alpha > 2; the "
                "mean can exist while the variance "
                "does not)"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, _variance(xm, alpha), claim, approx,
                "a Pareto variance is "
                "alpha*x_m^2/((alpha-1)^2 (alpha-2))",
                [(xm * xm,
                  "x_m^2 quoted as the variance -- "
                  "the variance is "
                  "alpha*x_m^2/((alpha-1)^2 (alpha-2))"),
                 (math.sqrt(_variance(xm, alpha)),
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
        elif alpha <= 2:
            results.append(_issue(
                "wrong_standard_deviation", claim,
                f"the standard deviation does not "
                f"exist (infinite), not "
                f"{_fmt(_num(raw))} (it is the square "
                "root of the variance, finite only "
                "for alpha > 2)"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw,
                math.sqrt(_variance(xm, alpha)),
                claim, approx,
                "a Pareto sd is the square root of "
                "alpha*x_m^2/((alpha-1)^2 (alpha-2))",
                [(xm,
                  "x_m quoted as the sd -- x_m is the "
                  "scale/minimum; the sd is "
                  "sqrt(alpha)*x_m/((alpha-1)*"
                  "sqrt(alpha-2))"),
                 (_variance(xm, alpha),
                  "the variance quoted as the sd -- "
                  "take its square root")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"),
            _median(xm, alpha), claim, approx,
            "a Pareto median is x_m * 2^(1/alpha): "
            "half the mass lies above it, and none "
            "below x_m",
            [(xm,
              "x_m quoted as the median -- x_m is "
              "the mode/minimum, with no mass below "
              "it; the median is x_m * 2^(1/alpha)"),
             (_mean(xm, alpha) if alpha > 1 else None,
              "the mean alpha*x_m/(alpha-1) quoted "
              "as the median -- mode < median < mean "
              "for this right-skewed distribution")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), xm, claim,
            approx,
            "a Pareto density peaks at the minimum "
            "x_m, where f(x_m) = alpha / x_m",
            [(_mean(xm, alpha) if alpha > 1 else None,
              "the mean alpha*x_m/(alpha-1) quoted "
              "as the mode -- the density peaks at "
              "x_m; the heavy tail pulls the mean "
              "right of the peak"),
             (_median(xm, alpha),
              "the median x_m * 2^(1/alpha) quoted "
              "as the mode -- the density peaks at "
              "x_m")])
    return results


def extract_pareto(content: str) -> list[dict]:
    """Stated Pareto-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_pareto(step.content)
        results.append({
            "step": step,
            "pareto_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def pareto(traces, *,
           agent_name: str | None = None,
           tag: str | None = None,
           limit: int = 10) -> dict:
    """Audit output steps for wrong Pareto maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in PARETO_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "pareto_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["pareto_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["pareto_claims_checked"] += checked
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
                "pareto_claims_checked": checked,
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
        checked = agent["pareto_claims_checked"]
        by_agent.append({
            **agent, "pareto_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["pareto_error_rate"] is None,
        -(a["pareto_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_pareto_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_pareto_claims": steps_with_claims,
        "pareto_claims_checked": claims_checked,
        "pareto_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "pareto_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Pareto tail/point-probability, "
            "density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from x_m and alpha stated with them -- "
            "so a Pareto distribution with x_m = 2, "
            "alpha = 3 has mode x_m = 2, median "
            "x_m * 2^(1/alpha) = 2.5198, mean "
            "alpha*x_m/(alpha-1) = 3, variance "
            "alpha*x_m^2/((alpha-1)^2 (alpha-2)) "
            "= 3, sd 1.7321, P(X <= 4) = 0.875 and "
            "f(2) = 1.5, not mean x_m = 2 (that is "
            "the mode) or variance x_m^2 = 4; the "
            "mean exists only for alpha > 1 and "
            "the variance only for alpha > 2. A "
            "bare Pareto(a, b) pair is not parsed, "
            "because texts disagree on parameter "
            "order, and generalised/Lomax forms "
            "are not distinguished; conditional "
            "sentences are not parsed. The judge "
            "checks that numbers appear in "
            "evidence, never recomputes "
            "1 - (x_m / x)^alpha or "
            "alpha*x_m/(alpha-1), so wrong Pareto "
            "maths passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims "
            "are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
