"""Rice audit: nu is the line-of-sight amplitude,
not the mean.

A Rice (Rician) variable is the amplitude of a
signal with a direct line-of-sight component of
amplitude nu plus scattered Gaussian noise of
per-component sd sigma, so it lives on
[0, infinity) and nu is where the signal would sit
with no noise -- not any centre measure of the
noisy amplitude. The mean is
sigma*sqrt(pi/2)*L_{1/2}(-nu^2/(2 sigma^2)) (a
Laguerre function of scaled Bessel I0/I1), always
above nu because noise can only push the expected
amplitude out; variance = 2 sigma^2 + nu^2 -
mean^2 (since E[X^2] = nu^2 + 2 sigma^2), sd its
root, and sqrt(nu^2 + 2 sigma^2) is the rms
amplitude, none of them. Mode and median have no
closed form (golden-section on the density,
bisection on the CDF). "Rice distribution with
nu = 4 and sigma = 2, so the mean is 4" passes
judging whenever 4 is grounded, even though the
mode is 4.4170, the median 4.4916, the mean
4.5448, the variance 3.3451 (not sigma^2 = 4, not
2 sigma^2 = 8, not E[X^2] = 24), the sd 1.8290
(not sigma = 2), P(X <= 4) = 0.3965 (not 0.5 --
nu is not the median), f(4) = 0.2070, and quoting
that density as P(X = 4) confuses a density with a
point probability (always 0). The Rician K factor
nu^2/(2 sigma^2) = 2 here is a power ratio, also
not a centre. Special case: nu = 0 is Rayleigh
with the same sigma (sigma = 2: mean 2.5066, mode
2, median 2.3548, variance 1.7168).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from nu and
sigma stated in the same sentence. The CDF is
1 - Q1(nu/sigma, x/sigma) (Marcum Q), computed as
a Poisson mixture of central chi-square CDFs --
(X/sigma)^2 is noncentral chi-square with 2 df --
since stdlib math has no Marcum Q or Bessel I.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(nu < 0, sigma <= 0, probability outside [0, 1],
negative variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "rice distribution"/"rician distribution" (or
-distributed) and state both nu and sigma (or the
nu/sigma symbols) with the claim -- a bare
Rice(nu, sigma) is not parsed and conditional
sentences are not parsed. "About" widens tolerance
to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

RICE_KINDS = (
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
    r"\b(?:rice|rician)[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_NU_RES = (
    re.compile(
        rf"(?:noncentrality\s+)?nu\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"ν\s*(?:is|=|:)\s*(?P<value>{_NUM})"),
)
_SIGMA_RES = (
    re.compile(
        rf"sigma\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"σ\s*(?:is|=|:)\s*(?P<value>{_NUM})"),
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


def _bessel_i_scaled(order, z):
    """exp(-z) * I_order(z) for order 0 or 1, z >= 0.

    Series with a term recurrence for moderate z;
    the standard 1/sqrt(2 pi z) asymptotic beyond
    z = 50, where the raw series terms overflow.
    """
    if z == 0:
        return 1.0 if order == 0 else 0.0
    if z > 50.0:
        base = 1.0 / math.sqrt(2.0 * math.pi * z)
        return base * (1.0 + (1.0 - 4.0 * order * order)
                       / (8.0 * z))
    term = 1.0 if order == 0 else z / 2.0
    total = term
    k = 0
    while True:
        k += 1
        term *= (z / 2.0) ** 2 / (k * (k + order))
        total += term
        if term < 1e-18 * total:
            break
    return math.exp(-z) * total


def _cdf(x, nu, sigma):
    if x <= 0:
        return 0.0
    # (X/sigma)^2 ~ noncentral chi-square, df 2,
    # noncentrality lam: Poisson(lam/2) mixture of
    # central chi-square CDFs with df 2 + 2j, whose
    # survival is exp(-t/2) * sum_{i<=j} (t/2)^i/i!.
    lam = (nu / sigma) ** 2
    half_t = (x / sigma) ** 2 / 2.0
    weight = math.exp(-lam / 2.0)  # Poisson j = 0
    poisson_term = 1.0  # (half_t)^i / i! at i = j
    survival_sum = 1.0  # sum_{i<=j} (half_t)^i / i!
    total = weight * (1.0 - math.exp(-half_t))
    j = 0
    while True:
        j += 1
        weight *= (lam / 2.0) / j
        poisson_term *= half_t / j
        survival_sum += poisson_term
        total += weight * (
            1.0 - math.exp(-half_t) * survival_sum)
        if j > lam / 2.0 and weight < 1e-16:
            break
        if j > 10000:  # pragma: no cover - safety cap
            break
    return min(max(total, 0.0), 1.0)


def _density(x, nu, sigma):
    if x <= 0:
        return 0.0
    # x/sigma^2 * exp(-(x-nu)^2/(2 sigma^2)) *
    # exp(-z) I0(z) with z = x nu / sigma^2: the
    # scaled Bessel keeps this finite for large z.
    z = x * nu / sigma ** 2
    return (x / sigma ** 2
            * math.exp(-(x - nu) ** 2
                       / (2.0 * sigma ** 2))
            * _bessel_i_scaled(0, z))


def _mean(nu, sigma):
    # sigma sqrt(pi/2) L_{1/2}(-nu^2/(2 sigma^2)),
    # with L_{1/2}(-z) = (1+z) e^{-z/2} I0(z/2)
    # + z e^{-z/2} I1(z/2) in scaled-Bessel form.
    z = nu * nu / (2.0 * sigma * sigma)
    laguerre = ((1.0 + z) * _bessel_i_scaled(0, z / 2.0)
                + z * _bessel_i_scaled(1, z / 2.0))
    return sigma * math.sqrt(math.pi / 2.0) * laguerre


def _variance(nu, sigma):
    return 2.0 * sigma ** 2 + nu ** 2 - _mean(nu, sigma) ** 2


def _mode(nu, sigma):
    # No closed form: golden-section search on the
    # (unimodal) density over [0, nu + 4 sigma].
    lo, hi = 0.0, nu + 4.0 * sigma
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    for _ in range(100):
        if _density(c, nu, sigma) < _density(d, nu, sigma):
            lo = c
            c = d
            d = lo + inv_phi * (hi - lo)
        else:
            hi = d
            d = c
            c = hi - inv_phi * (hi - lo)
    return (lo + hi) / 2.0


def _median(nu, sigma):
    lo, hi = 0.0, max(nu, sigma)
    while _cdf(hi, nu, sigma) < 0.5:
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _cdf(mid, nu, sigma) < 0.5:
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
    nu_match = _first(_NU_RES, sentence)
    sigma_match = _first(_SIGMA_RES, sentence)
    if nu_match is None or sigma_match is None:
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
    nu = _num(nu_match.group("value"))
    sigma = _num(sigma_match.group("value"))
    if nu < 0 or sigma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"nu = {_fmt(nu)} and sigma = "
            f"{_fmt(sigma)} is impossible: the "
            "line-of-sight amplitude nu is never "
            "negative and the noise sigma must be "
            "positive")]
    rms = math.sqrt(nu ** 2 + 2.0 * sigma ** 2)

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
            expected = _cdf(x, nu, sigma)
        else:
            expected = 1.0 - _cdf(x, nu, sigma)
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
            f"rice distribution with nu = {_fmt(nu)} "
            f"and sigma = {_fmt(sigma)}: P(X <= x) = "
            "1 - Q1(nu/sigma, x/sigma), the Marcum Q "
            "function, for x >= 0 (0 below 0 -- the "
            "support starts at 0, it is an "
            "amplitude), so P(X <= nu) is not 0.5",
            [(_density(x, nu, sigma) if op == "="
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - nu) < 1e-9
              and op != "=" else None,
              "0.5 quoted at x = nu -- nu is the "
              "line-of-sight amplitude, not the "
              "median; less than half the mass lies "
              "below it"),
             (0.5 if abs(x - rms) < 1e-9
              and op != "=" else None,
              "0.5 quoted at x = sqrt(nu^2 + "
              "2 sigma^2) -- that is the rms "
              "amplitude sqrt(E[X^2]), not the "
              "median; more than half the mass lies "
              "below it"),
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
                f"{_fmt(_density(x, nu, sigma))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, nu, sigma), claim, approx,
            "a rice density is x/sigma^2 * "
            "exp(-(x^2+nu^2)/(2 sigma^2)) * "
            "I0(x nu/sigma^2) for x >= 0 (0 at and "
            "below 0 -- the x factor), peaking at "
            "the mode, which has no closed form",
            [(_cdf(x, nu, sigma),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_density(_mode(nu, sigma), nu, sigma)
              if abs(x) < 1e-9 else None,
              "the peak density quoted at x = 0 -- "
              "the density at 0 is 0 (the x factor); "
              "it peaks at the mode")])
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), _mean(nu, sigma),
            claim, approx,
            "a rice mean is sigma*sqrt(pi/2)*"
            "L_{1/2}(-nu^2/(2 sigma^2)), always "
            "above nu: noise pushes the expected "
            "amplitude out past the line-of-sight "
            "amplitude",
            [(nu,
              "nu quoted as the mean -- nu is the "
              "line-of-sight amplitude with no "
              "noise; the noisy amplitude averages "
              "above it"),
             (sigma,
              "sigma quoted as the mean -- sigma "
              "is the per-component noise sd, not "
              "a centre measure"),
             (rms,
              "sqrt(nu^2 + 2 sigma^2) quoted as "
              "the mean -- that is the rms "
              "amplitude sqrt(E[X^2]), not E[X]; "
              "rms > mean whenever the variance "
              "is positive"),
             (nu ** 2 / (2.0 * sigma ** 2),
              "the Rician K factor nu^2/(2 sigma^2) "
              "quoted as the mean -- K is a "
              "direct-to-scattered power ratio, "
              "not a centre measure"),
             (_mode(nu, sigma),
              "the mode quoted as the mean -- "
              "the peak sits left of the mean "
              "for this right-skewed distribution"),
             (_median(nu, sigma),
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
                raw, _variance(nu, sigma), claim, approx,
                "a rice variance is 2 sigma^2 + nu^2 "
                "- mean^2, since E[X^2] = nu^2 + "
                "2 sigma^2",
                [(sigma ** 2,
                  "sigma^2 quoted as the variance "
                  "-- sigma is the per-component "
                  "noise sd; the amplitude variance "
                  "is 2 sigma^2 + nu^2 - mean^2"),
                 (2.0 * sigma ** 2,
                  "2 sigma^2 quoted as the variance "
                  "-- that is the total scattered "
                  "power E[X^2] - nu^2, not the "
                  "variance of X"),
                 (nu ** 2 + 2.0 * sigma ** 2,
                  "nu^2 + 2 sigma^2 quoted as the "
                  "variance -- that is E[X^2]; "
                  "variance = E[X^2] - mean^2"),
                 (math.sqrt(_variance(nu, sigma)),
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
                math.sqrt(_variance(nu, sigma)), claim,
                approx,
                "a rice sd is sqrt(2 sigma^2 + nu^2 "
                "- mean^2), below sigma when the "
                "line-of-sight component dominates",
                [(sigma,
                  "sigma quoted as the sd -- sigma "
                  "is the per-component noise sd, "
                  "not the sd of the amplitude"),
                 (_variance(nu, sigma),
                  "the variance quoted as the sd -- "
                  "take its square root")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"),
            _median(nu, sigma), claim, approx,
            "a rice median has no closed form; "
            "half the mass lies above it, and none "
            "below 0",
            [(nu,
              "nu quoted as the median -- nu is "
              "the line-of-sight amplitude; less "
              "than half the mass lies below it"),
             (rms,
              "sqrt(nu^2 + 2 sigma^2) quoted as "
              "the median -- that is the rms "
              "amplitude; more than half the mass "
              "lies below it"),
             (_mode(nu, sigma),
              "the mode quoted as the median -- "
              "mode < median < mean here"),
             (_mean(nu, sigma),
              "the mean quoted as the median -- "
              "mode < median < mean here")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), _mode(nu, sigma),
            claim, approx,
            "a rice density peaks where its "
            "derivative vanishes -- no closed "
            "form, found numerically; the peak "
            "sits above nu (at sigma when nu = 0, "
            "the Rayleigh case)",
            [(nu,
              "nu quoted as the mode -- nu is "
              "the line-of-sight amplitude; the "
              "density peaks above it"),
             (sigma if nu > 0 else None,
              "sigma quoted as the mode -- sigma "
              "is the mode only when nu = 0 "
              "(Rayleigh); with a line-of-sight "
              "component the peak moves right"),
             (_mean(nu, sigma),
              "the mean quoted as the mode -- "
              "the right tail pulls the mean "
              "right of the peak"),
             (0.0,
              "0 quoted as the mode -- the support "
              "starts at 0 but the density there "
              "is 0 (the x factor); it peaks at "
              "the mode")])
    return results


def extract_rice(content: str) -> list[dict]:
    """Stated rice-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_rice(step.content)
        results.append({
            "step": step,
            "rice_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def rice(traces, *,
         agent_name: str | None = None,
         tag: str | None = None,
         limit: int = 10) -> dict:
    """Audit output steps for wrong rice maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in RICE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "rice_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["rice_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["rice_claims_checked"] += checked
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
                "rice_claims_checked": checked,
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
        checked = agent["rice_claims_checked"]
        by_agent.append({
            **agent, "rice_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["rice_error_rate"] is None,
        -(a["rice_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_rice_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_rice_claims": steps_with_claims,
        "rice_claims_checked": claims_checked,
        "rice_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "rice_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated rice tail/point-probability, "
            "density, mean, variance, standard-"
            "deviation, median and mode claims in "
            "output steps are recomputed from nu "
            "and sigma stated with them -- so a "
            "rice distribution with nu = 4 and "
            "sigma = 2 has mode 4.4170, median "
            "4.4916, mean sigma*sqrt(pi/2)*"
            "L_{1/2}(-nu^2/(2 sigma^2)) = 4.5448, "
            "variance 2 sigma^2 + nu^2 - mean^2 = "
            "3.3451, sd 1.8290, P(X <= 4) = 0.3965 "
            "and f(4) = 0.2070, not mean nu = 4 "
            "(the line-of-sight amplitude), "
            "P(X <= nu) = 0.5, variance sigma^2 "
            "= 4 or 2 sigma^2 = 8, or sd sigma "
            "= 2. Conditional sentences are not "
            "parsed. The judge checks that numbers "
            "appear in evidence, never recomputes "
            "the Marcum-Q CDF or the Laguerre/"
            "Bessel mean, so wrong rice maths "
            "passes judging whenever its numbers "
            "are grounded -- judge_passed=true "
            "on a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero -- "
            "when none was stated."),
    }
