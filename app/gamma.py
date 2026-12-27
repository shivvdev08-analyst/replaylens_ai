"""Gamma audit: waiting time, shape times scale.

A gamma distribution models a positive waiting time
-- the sum of shape-many exponential waits. With
shape k and scale theta its mean is k * theta, not
k / theta: "gamma distribution with shape k = 2,
scale theta = 3, so the mean is 0.6667" passes
judging whenever 0.6667 is grounded, even though
k / theta treats the scale as a rate. The rate form
divides by lambda = 1 / theta, so k / lambda is
the same k * theta = 6. The variance k * theta^2
= 18 squares the scale (k * theta = 6 drops the
square), the mode (k - 1) * theta = 3 is one
exponential wait below the mean, and quoting the
density f(3) = 0.1226 as P(X = 3) confuses a
density with a point probability (always 0 for a
continuous variable).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from shape and
scale (or rate) stated in the same sentence. The
CDF is the regularized lower incomplete gamma
P(k, x / theta), evaluated by series / continued
fraction; the median is found by bisection on it.

Kinds: wrong_probability, wrong_density, wrong_mean,
wrong_variance, wrong_standard_deviation,
wrong_median, wrong_mode, invalid_configuration
(shape/scale/rate <= 0, scale and rate inconsistent,
probability outside [0, 1], negative mean/median/
mode/variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "gamma distribution"/"gamma-distributed" and
state shape plus scale or rate with the claim --
a bare Gamma(a, b) pair is not parsed, because
texts disagree on whether b is a scale or a rate;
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

GAMMA_KINDS = (
    "wrong_probability", "wrong_density", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_median", "wrong_mode",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"memoryless|given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"gamma\s*(?:distribution|distributed)", re.IGNORECASE)
_SHAPE_RES = (
    re.compile(
        rf"shape\s*(?:k|alpha|α)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bk\b|alpha|α)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_SCALE_RES = (
    re.compile(
        rf"scale\s*(?:theta|θ)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:theta|θ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_RATE_RES = (
    re.compile(
        rf"rate\s*(?:lambda|λ)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:lambda|λ)\s*(?:is|=|:)\s*"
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


def _cdf(x, k, theta):
    """P(X <= x) = P(k, x/theta), regularized lower
    incomplete gamma: series below k + 1, continued
    fraction for the upper tail above it."""
    if x <= 0.0:
        return 0.0
    z = x / theta
    log_factor = (-z + k * math.log(z)
                  - math.lgamma(k))
    if z < k + 1.0:
        term = total = 1.0 / k
        for n in range(1, 1000):
            term *= z / (k + n)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return total * math.exp(log_factor)
    tiny = 1e-300
    b = z + 1.0 - k
    c = 1.0 / tiny
    d = 1.0 / b if b != 0 else 1.0 / tiny
    h = d
    for i in range(1, 1000):
        an = -i * (i - k)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return 1.0 - math.exp(log_factor) * h


def _density(x, k, theta):
    if x < 0.0:
        return 0.0
    if x == 0.0:
        if k < 1.0:
            return math.inf
        return 1.0 / theta if k == 1.0 else 0.0
    return math.exp(
        (k - 1.0) * math.log(x) - x / theta
        - math.lgamma(k) - k * math.log(theta))


def _median(k, theta):
    lo, hi = 0.0, max(k * theta, theta)
    while _cdf(hi, k, theta) < 0.5:
        hi *= 2.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if _cdf(mid, k, theta) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    shape_match = _first(_SHAPE_RES, sentence)
    scale_match = _first(_SCALE_RES, sentence)
    rate_match = _first(_RATE_RES, sentence)
    if shape_match is None or (
            scale_match is None and rate_match is None):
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
    k = _num(shape_match.group("value"))
    theta = (_num(scale_match.group("value"))
             if scale_match is not None else None)
    rate = (_num(rate_match.group("value"))
            if rate_match is not None else None)
    if k <= 0 or (theta is not None and theta <= 0) or (
            rate is not None and rate <= 0):
        return [_issue(
            "invalid_configuration", claim,
            f"shape k = {_fmt(k)}"
            + (f", scale theta = {_fmt(theta)}"
               if theta is not None else "")
            + (f", rate lambda = {_fmt(rate)}"
               if rate is not None else "")
            + " is impossible: a gamma distribution "
            "needs shape, scale and rate all positive")]
    if theta is not None and rate is not None and (
            abs(rate - 1.0 / theta)
            > 0.01 * max(rate, 1.0 / theta)):
        return [_issue(
            "invalid_configuration", claim,
            f"scale theta = {_fmt(theta)} and rate "
            f"lambda = {_fmt(rate)} disagree: rate is "
            "1 / scale, so theta = "
            f"{_fmt(theta)} means lambda = "
            f"{_fmt(1.0 / theta)}, not {_fmt(rate)}")]
    if theta is None:
        theta = 1.0 / rate
    mean = k * theta
    variance = k * theta ** 2
    sd = math.sqrt(k) * theta
    median = _median(k, theta)
    mode = (k - 1.0) * theta if k >= 1.0 else 0.0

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
            expected = _cdf(x, k, theta)
        else:
            expected = 1.0 - _cdf(x, k, theta)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        density = _density(x, k, theta)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"gamma distribution with shape k = "
            f"{_fmt(k)}, scale theta = {_fmt(theta)}: "
            "P(X <= x) is the regularized lower "
            "incomplete gamma P(k, x / theta)",
            [(density if op == "=" and math.isfinite(density)
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (1.0 - math.exp(-x / theta)
              if op in ("<=", "≤", "<") and x >= 0
              and k != 1.0 else None,
              "the exponential answer 1 - exp(-x / "
              "theta) -- that is shape k = 1 (one wait); "
              "shape k waits need the incomplete gamma"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the two tails sum to 1")],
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
                f"{_fmt(_density(x, k, theta))})"))
            continue
        expected = _density(x, k, theta)
        if not math.isfinite(expected):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is unbounded, not "
                f"{_fmt(_num(raw))}: with shape k below "
                "1 the gamma density blows up at 0"))
            continue
        _check(
            results, "wrong_density", label, raw,
            expected, claim, approx,
            "a gamma density is x^(k - 1) "
            "exp(-x / theta) / (Gamma(k) theta^k) "
            "for x >= 0, 0 below",
            [(_cdf(x, k, theta),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x")])
    if mean_match is not None:
        raw = mean_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(_num(raw))} is "
                "impossible: a gamma variable is a "
                "positive waiting time, so its mean "
                f"k * theta = {_fmt(mean)} is positive"))
        else:
            _check(
                results, "wrong_mean", "the mean", raw,
                mean, claim, approx,
                f"a gamma mean is shape * scale = "
                f"{_fmt(k)} * {_fmt(theta)} -- shape-many "
                "waits of average length theta",
                [(k / theta,
                  "shape / scale quoted as the mean -- "
                  "that treats the scale theta as a rate; "
                  "the rate form is k / lambda with "
                  "lambda = 1 / theta, which is k * theta"),
                 (theta if k != 1.0 else None,
                  "the scale theta quoted as the mean -- "
                  "that is one exponential wait (shape "
                  "k = 1); the mean adds k of them"),
                 (mode if mode != mean else None,
                  "the mode (k - 1) * theta quoted as "
                  "the mean -- the peak sits one wait "
                  "below the mean k * theta")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                "negative (here variance = k * theta^2 "
                f"= {_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "a gamma variance is k * theta^2 -- "
                "variances of the k waits add, each "
                "theta^2",
                [(k * theta if theta != 1.0 else None,
                  "the scale not squared: k * theta is "
                  "the mean, not the variance -- each "
                  "wait contributes theta^2"),
                 (theta ** 2 if k != 1.0 else None,
                  "theta^2 quoted as the variance -- "
                  "that is one exponential wait (shape "
                  "k = 1); k waits give k * theta^2"),
                 (mean ** 2 if mean ** 2 != variance
                  else None,
                  "the mean squared quoted as the "
                  "variance -- (k * theta)^2 squares the "
                  "shape too; the variance is k * theta^2")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is sqrt(k) * theta = {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd,
                claim, approx,
                "the sd of a gamma is sqrt(k) * theta, "
                "the square root of k * theta^2",
                [(variance if variance != sd else None,
                  "the variance quoted as the standard "
                  "deviation -- the sd is its square root"),
                 (theta if k != 1.0 and theta != sd
                  else None,
                  "the scale theta quoted as the sd -- "
                  "that is one wait's sd (shape k = 1); "
                  "k waits give sqrt(k) * theta")])
    if median_match is not None:
        raw = median_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                "impossible: a gamma variable is "
                f"positive (here the median is "
                f"{_fmt(median)})"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a gamma median has no closed form; it "
                "is the x with P(k, x / theta) = 0.5, "
                "found numerically",
                [(mean if mean != median else None,
                  "the mean quoted as the median -- the "
                  "right-skewed gamma pulls the mean "
                  "above the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(_num(raw))} is "
                "impossible: a gamma variable is "
                "positive"))
        else:
            _check(
                results, "wrong_mode", "the mode", raw,
                mode, claim, approx,
                "a gamma density peaks at "
                "(k - 1) * theta for shape k >= 1, "
                "and at 0 below that",
                [(mean if mean != mode else None,
                  "the mean quoted as the mode -- the "
                  "mode is (k - 1) * theta, one wait "
                  "below the mean k * theta")])
    return results


def extract_gamma(content: str) -> list[dict]:
    """Stated gamma-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_gamma(step.content)
        results.append({
            "step": step,
            "gamma_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def gamma(traces, *,
          agent_name: str | None = None,
          tag: str | None = None,
          limit: int = 10) -> dict:
    """Audit output steps for wrong gamma maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in GAMMA_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "gamma_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["gamma_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["gamma_claims_checked"] += checked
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
                "gamma_claims_checked": checked,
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
        checked = agent["gamma_claims_checked"]
        by_agent.append({
            **agent, "gamma_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["gamma_error_rate"] is None,
        -(a["gamma_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_gamma_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_gamma_claims": steps_with_claims,
        "gamma_claims_checked": claims_checked,
        "gamma_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "gamma_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated gamma tail/point-probability, "
            "density, mean, variance, standard-"
            "deviation, median and mode claims in "
            "output steps are recomputed from shape "
            "and scale (or rate) stated with them -- "
            "so a gamma distribution with shape "
            "k = 2, scale theta = 3 gives mean "
            "k * theta = 6, not 0.6667 (k / theta "
            "treats the scale as a rate; the rate "
            "form k / lambda with lambda = 1 / theta "
            "is the same 6), variance k * theta^2 "
            "= 18, mode (k - 1) * theta = 3, and "
            "P(X <= 6) = 0.594. A bare Gamma(a, b) "
            "pair is not parsed, because texts "
            "disagree on whether b is scale or rate; "
            "conditional sentences are not parsed. "
            "The judge checks that numbers appear in "
            "evidence, never recomputes k * theta or "
            "the incomplete gamma, so wrong gamma "
            "maths passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
