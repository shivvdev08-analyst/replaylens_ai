"""Inverse Gaussian audit: mu is the mean, and
"inverse" does not mean 1/mu.

An inverse Gaussian (Wald) variable is the first
hitting time of a Brownian motion with positive
drift -- the time to absorption, failure or a
threshold -- so it lives on (0, infinity) and is
right-skewed. Mu is exactly the mean, lambda the
shape: variance = mu^3/lambda (not mu/lambda, not
mu^2/lambda), sd = mu*sqrt(mu/lambda), mode =
mu*(sqrt(1 + (3 mu/(2 lambda))^2) - 3 mu/(2
lambda)), and the median has no closed form. The
name comes from the reciprocal relationship
between its cumulant generating function and the
Gaussian's, not from inverting mu. "Inverse
gaussian distribution with mu = 4 and lambda =
16, so the median is 4" passes judging whenever 4
is grounded, even though the mode is 2.7720, the
median 3.5620, the mean 4, the variance
mu^3/lambda = 4 (not mu/lambda = 0.25, not
mu^2/lambda = 1), the sd 2 (not sqrt(mu/lambda)
= 0.5), P(X <= 4) = 0.5944 (not 0.5 -- mu is the
mean, not the median, and the right tail pulls
the mean above the median), f(4) = 0.1995, and
quoting that density as P(X = 4) confuses a
density with a point probability (always 0).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation,
median and mode claims and recomputes them from
mu and lambda stated in the same sentence. The
CDF is Phi(sqrt(lambda/x)*(x/mu - 1)) +
exp(2 lambda/mu)*Phi(-sqrt(lambda/x)*(x/mu + 1)),
computed in log space for the second term so a
large lambda/mu cannot overflow.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(mu <= 0, lambda <= 0, probability outside
[0, 1], negative variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "inverse gaussian distribution"/"wald
distribution" (or -distributed) and state both mu
and lambda (or the mu/lambda symbols) with the
claim -- a bare IG(mu, lambda) is not parsed and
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

INVERSE_GAUSSIAN_KINDS = (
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
    r"\b(?:inverse[-\s]*gaussian|wald)[-\s]*"
    r"(?:distribution|distributed)",
    re.IGNORECASE)
_MU_RES = (
    re.compile(
        rf"\bmu\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"μ\s*(?:is|=|:)\s*(?P<value>{_NUM})"),
)
_LAMBDA_RES = (
    re.compile(
        rf"\blambda\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"λ\s*(?:is|=|:)\s*(?P<value>{_NUM})"),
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


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _log_phi_neg(t):
    """log Phi(-t) for t >= 0, stable for large t."""
    if t < 10.0:
        return math.log(0.5 * math.erfc(t / math.sqrt(2.0)))
    # Asymptotic: Phi(-t) ~ phi(t)/t * (1 - 1/t^2).
    return (-0.5 * t * t - 0.5 * math.log(2.0 * math.pi)
            - math.log(t) + math.log1p(-1.0 / (t * t)))


def _cdf(x, mu, lam):
    if x <= 0:
        return 0.0
    root = math.sqrt(lam / x)
    first = _phi(root * (x / mu - 1.0))
    # exp(2 lam/mu) * Phi(-root*(x/mu + 1)) in log
    # space: the exponential alone overflows when
    # lambda/mu is large, the product never does.
    second = math.exp(
        2.0 * lam / mu
        + _log_phi_neg(root * (x / mu + 1.0)))
    return min(max(first + second, 0.0), 1.0)


def _density(x, mu, lam):
    if x <= 0:
        return 0.0
    return (math.sqrt(lam / (2.0 * math.pi * x ** 3))
            * math.exp(-lam * (x - mu) ** 2
                       / (2.0 * mu ** 2 * x)))


def _variance(mu, lam):
    return mu ** 3 / lam


def _mode(mu, lam):
    ratio = 3.0 * mu / (2.0 * lam)
    return mu * (math.sqrt(1.0 + ratio ** 2) - ratio)


def _median(mu, lam):
    lo, hi = 0.0, mu
    while _cdf(hi, mu, lam) < 0.5:
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _cdf(mid, mu, lam) < 0.5:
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
    mu_match = _first(_MU_RES, sentence)
    lambda_match = _first(_LAMBDA_RES, sentence)
    if mu_match is None or lambda_match is None:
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
    mu = _num(mu_match.group("value"))
    lam = _num(lambda_match.group("value"))
    if mu <= 0 or lam <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"mu = {_fmt(mu)} and lambda = "
            f"{_fmt(lam)} is impossible: mu is the "
            "mean of a positive hitting time and "
            "lambda its shape, so both must be "
            "positive")]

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
            expected = _cdf(x, mu, lam)
        else:
            expected = 1.0 - _cdf(x, mu, lam)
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
            f"inverse gaussian distribution with "
            f"mu = {_fmt(mu)} and lambda = "
            f"{_fmt(lam)}: P(X <= x) = "
            "Phi(sqrt(lambda/x)*(x/mu - 1)) + "
            "exp(2 lambda/mu)*Phi(-sqrt(lambda/x)*"
            "(x/mu + 1)) for x > 0 (0 at and below "
            "0 -- a hitting time is positive), so "
            "P(X <= mu) is not 0.5",
            [(_density(x, mu, lam) if op == "="
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - mu) < 1e-9
              and op != "=" else None,
              "0.5 quoted at x = mu -- mu is the "
              "mean, not the median; the right "
              "tail pulls the mean above the "
              "median, so more than half the "
              "mass lies below mu"),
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
                "impossible: densities are never negative "
                f"(here {label} = "
                f"{_fmt(_density(x, mu, lam))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, mu, lam), claim, approx,
            "an inverse gaussian density is "
            "sqrt(lambda/(2 pi x^3)) * "
            "exp(-lambda (x-mu)^2/(2 mu^2 x)) for "
            "x > 0 (0 at and below 0), peaking at "
            "the mode, left of mu",
            [(_cdf(x, mu, lam),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_density(_mode(mu, lam), mu, lam)
              if abs(x) < 1e-9 else None,
              "the peak density quoted at x = 0 -- "
              "the density at 0 is 0; it peaks at "
              "the mode")])
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), mu,
            claim, approx,
            "an inverse gaussian mean is mu "
            "itself: mu is the expected hitting "
            "time, and \"inverse\" names the "
            "reciprocal cumulant relationship "
            "with the Gaussian, not 1/mu",
            [(lam,
              "lambda quoted as the mean -- lambda "
              "is the shape; it sets the variance "
              "mu^3/lambda, not the centre"),
             (1.0 / mu,
              "1/mu quoted as the mean -- "
              "\"inverse\" does not invert mu; "
              "the mean is mu"),
             (_mode(mu, lam),
              "the mode quoted as the mean -- "
              "the peak sits left of the mean "
              "for this right-skewed distribution"),
             (_median(mu, lam),
              "the median quoted as the mean -- "
              "mode < median < mean here")])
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
                raw, _variance(mu, lam), claim, approx,
                "an inverse gaussian variance is "
                "mu^3/lambda -- the cube is what "
                "makes the spread grow fast with "
                "the mean hitting time",
                [(mu / lam,
                  "mu/lambda quoted as the variance "
                  "-- the variance is mu^3/lambda; "
                  "two powers of mu are missing"),
                 (mu ** 2 / lam,
                  "mu^2/lambda quoted as the "
                  "variance -- the variance is "
                  "mu^3/lambda, one more power "
                  "of mu"),
                 (mu ** 3,
                  "mu^3 quoted as the variance -- "
                  "divide by lambda: mu^3/lambda"),
                 (math.sqrt(_variance(mu, lam)),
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
                math.sqrt(_variance(mu, lam)), claim,
                approx,
                "an inverse gaussian sd is "
                "mu*sqrt(mu/lambda), the root of "
                "mu^3/lambda",
                [(math.sqrt(mu / lam),
                  "sqrt(mu/lambda) quoted as the "
                  "sd -- the sd is "
                  "mu*sqrt(mu/lambda); a factor "
                  "of mu is missing"),
                 (_variance(mu, lam),
                  "the variance quoted as the sd -- "
                  "take its square root")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"),
            _median(mu, lam), claim, approx,
            "an inverse gaussian median has no "
            "closed form; half the mass lies "
            "above it, and none at or below 0",
            [(mu,
              "mu quoted as the median -- mu is "
              "the mean; the right tail pulls it "
              "above the median"),
             (_mode(mu, lam),
              "the mode quoted as the median -- "
              "mode < median < mean here")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), _mode(mu, lam),
            claim, approx,
            "an inverse gaussian density peaks "
            "at mu*(sqrt(1 + (3 mu/(2 lambda))^2) "
            "- 3 mu/(2 lambda)), left of mu -- "
            "the likeliest hitting time is "
            "earlier than the average one",
            [(mu,
              "mu quoted as the mode -- mu is "
              "the mean; the density peaks "
              "left of it"),
             (_median(mu, lam),
              "the median quoted as the mode -- "
              "mode < median < mean here"),
             (0.0,
              "0 quoted as the mode -- the "
              "support starts at 0 but the "
              "density there is 0; it peaks at "
              "the mode")])
    return results


def extract_inverse_gaussian(content: str) -> list[dict]:
    """Stated inverse-gaussian-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_inverse_gaussian(step.content)
        results.append({
            "step": step,
            "inverse_gaussian_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def inverse_gaussian(traces, *,
                     agent_name: str | None = None,
                     tag: str | None = None,
                     limit: int = 10) -> dict:
    """Audit output steps for wrong inverse gaussian maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in INVERSE_GAUSSIAN_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "inverse_gaussian_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "inverse_gaussian_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["inverse_gaussian_claims_checked"] \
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
                "inverse_gaussian_claims_checked": checked,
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
        checked = agent["inverse_gaussian_claims_checked"]
        by_agent.append({
            **agent, "inverse_gaussian_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["inverse_gaussian_error_rate"] is None,
        -(a["inverse_gaussian_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_inverse_gaussian_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_inverse_gaussian_claims":
            steps_with_claims,
        "inverse_gaussian_claims_checked": claims_checked,
        "inverse_gaussian_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "inverse_gaussian_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated inverse gaussian tail/point-"
            "probability, density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from mu and lambda stated with them "
            "-- so an inverse gaussian "
            "distribution with mu = 4 and lambda "
            "= 16 has mode 2.7720, median 3.5620, "
            "mean mu = 4, variance mu^3/lambda = "
            "4, sd 2, P(X <= 4) = 0.5944 and "
            "f(4) = 0.1995, not median/mode mu = 4 "
            "(mu is the mean), P(X <= mu) = 0.5, "
            "variance mu/lambda = 0.25 or "
            "mu^2/lambda = 1, or sd "
            "sqrt(mu/lambda) = 0.5. Conditional "
            "sentences are not parsed. The judge "
            "checks that numbers appear in "
            "evidence, never recomputes the "
            "two-Phi CDF or the mu^3/lambda "
            "variance, so wrong inverse gaussian "
            "maths passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims "
            "are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
