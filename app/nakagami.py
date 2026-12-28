"""Nakagami audit: Omega is E[X^2], not the mean.

A Nakagami variable (shape m, spread Omega) models
a fading signal amplitude, so it lives on
[0, infinity) and Omega = E[X^2] -- which is
exactly where the traps come from. Its centre
measures split apart: mode = sqrt(Omega(2m-1)/(2m))
(m > 1/2; 0 for m <= 1/2), median has no closed
form (found by bisection on the CDF), mean =
Gamma(m+1/2)/Gamma(m) * sqrt(Omega/m), variance =
Omega - mean^2, sd = sqrt(Omega - mean^2), and
sqrt(Omega) is the rms amplitude, none of them.
"Nakagami distribution with m = 2 and omega = 9,
so the mean is 3" passes judging whenever 3 is
grounded, even though sqrt(Omega) is not any
centre measure: the mode is 2.5981, the median
2.7482, the mean 2.8200, the variance 1.0478
(not Omega = 9, which is E[X^2]), the sd 1.0236,
P(X <= 3) = 0.5940 (not 0.5 -- sqrt(Omega) is not
the median), f(3) = 0.3609, and quoting that
density as P(X = 3) confuses a density with a
point probability (always 0). Quoting Omega
itself, or the shape m, as the mean are the other
classic slips. Special cases: m = 1 is Rayleigh
with sigma = sqrt(Omega/2) (Omega = 2: mean
1.2533, mode 1), m = 1/2 is the half-normal
(Omega = 1: mean 0.7979, mode 0).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from m and
Omega stated in the same sentence. The CDF is the
regularised lower incomplete gamma P(m, m x^2 /
Omega), reusing the chi audit's series / continued
fraction (stdlib math has no gammainc).

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(m <= 0, Omega <= 0, probability outside [0, 1],
negative variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "nakagami distribution"/"nakagami-distributed"
and state both m and omega (or the Omega symbol)
with the claim -- a bare Nakagami(m, Omega) is not
parsed and conditional sentences are not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .chi_distribution import _gammainc_reg
from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

NAKAGAMI_KINDS = (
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
    r"\bnakagami[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_M_RES = (
    re.compile(
        rf"shape\s+m\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bm\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_OMEGA_RES = (
    re.compile(
        rf"(?:spread\s+)?omega\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"Ω\s*(?:is|=|:)\s*(?P<value>{_NUM})"),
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


def _cdf(x, m, omega):
    if x < 0:
        return 0.0
    return _gammainc_reg(m, m * x * x / omega)


def _density(x, m, omega):
    if x < 0:
        return 0.0
    if x == 0:
        if m > 0.5:
            return 0.0
        if m == 0.5:
            return math.sqrt(2.0 / (math.pi * omega))
        return math.inf  # unbounded at 0 for m < 1/2
    return math.exp(
        math.log(2.0) + m * math.log(m)
        - math.lgamma(m) - m * math.log(omega)
        + (2.0 * m - 1.0) * math.log(x)
        - m * x * x / omega)


def _mean(m, omega):
    return (math.exp(math.lgamma(m + 0.5)
                     - math.lgamma(m))
            * math.sqrt(omega / m))


def _variance(m, omega):
    return omega - _mean(m, omega) ** 2


def _mode(m, omega):
    if m <= 0.5:
        return 0.0
    return math.sqrt(omega * (2.0 * m - 1.0) / (2.0 * m))


def _median(m, omega):
    # No closed form: bisect the CDF (monotone on
    # [0, infinity)); double the bracket until it
    # holds the median.
    lo, hi = 0.0, math.sqrt(omega)
    while _cdf(hi, m, omega) < 0.5:
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _cdf(mid, m, omega) < 0.5:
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
    m_match = _first(_M_RES, sentence)
    omega_match = _first(_OMEGA_RES, sentence)
    if m_match is None or omega_match is None:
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
    m = _num(m_match.group("value"))
    omega = _num(omega_match.group("value"))
    if m <= 0 or omega <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"m = {_fmt(m)} and omega = {_fmt(omega)} "
            "is impossible: the shape m and spread "
            "omega = E[X^2] must both be positive")]
    rms = math.sqrt(omega)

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
            expected = _cdf(x, m, omega)
        else:
            expected = 1.0 - _cdf(x, m, omega)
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
            f"nakagami distribution with m = {_fmt(m)} "
            f"and omega = {_fmt(omega)}: P(X <= x) = "
            "P(m, m x^2/omega), the regularised lower "
            "incomplete gamma, for x >= 0 (0 below "
            "0 -- the support starts at 0, it is an "
            "amplitude), so P(X <= sqrt(omega)) is "
            "not 0.5",
            [(_density(x, m, omega) if op == "="
              and math.isfinite(_density(x, m, omega))
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - rms) < 1e-9
              and op != "=" else None,
              "0.5 quoted at x = sqrt(omega) -- "
              "sqrt(omega) is the rms amplitude "
              "sqrt(E[X^2]), not the median; more "
              "than half the mass lies below it"),
             (0.5 if abs(x - _mode(m, omega)) < 1e-6
              and op != "=" else None,
              "0.5 quoted at the mode -- the mode "
              "sqrt(omega(2m-1)/(2m)) is the peak, "
              "not the median; less than half the "
              "mass lies below it"),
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
                f"{_fmt(_density(x, m, omega))})"))
            continue
        if math.isinf(_density(x, m, omega)):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is unbounded, not "
                f"{_fmt(_num(raw))} (for m < 1/2 the "
                "nakagami density diverges at x = 0)"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, m, omega), claim, approx,
            "a nakagami density is 2 m^m x^(2m-1) "
            "exp(-m x^2/omega) / (Gamma(m) omega^m) "
            "for x >= 0 (0 below 0, and at x = 0 "
            "when m > 1/2), peaking at the mode "
            "sqrt(omega(2m-1)/(2m))",
            [(_cdf(x, m, omega),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_density(_mode(m, omega), m, omega)
              if abs(x) < 1e-9 and m > 0.5 else None,
              "the peak density quoted at x = 0 -- "
              "the density at 0 is 0 when m > 1/2 "
              "(the x^(2m-1) factor); it peaks at "
              "the mode")])
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), _mean(m, omega),
            claim, approx,
            "a nakagami mean is Gamma(m+1/2)/Gamma(m) "
            "* sqrt(omega/m), always below "
            "sqrt(omega): mode < median < mean < "
            "sqrt(omega)",
            [(rms,
              "sqrt(omega) quoted as the mean -- "
              "that is the rms amplitude "
              "sqrt(E[X^2]), not E[X]; rms > mean "
              "whenever the variance is positive"),
             (omega,
              "omega quoted as the mean -- omega "
              "is E[X^2], the mean of the squared "
              "amplitude, not of X itself"),
             (m,
              "m quoted as the mean -- m is the "
              "shape (fading severity), not a "
              "centre measure"),
             (_mode(m, omega),
              "the mode quoted as the mean -- "
              "mode < median < mean for this "
              "right-skewed distribution"),
             (_median(m, omega),
              "the median quoted as the mean -- "
              "mode < median < mean for this "
              "right-skewed distribution")])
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
                raw, _variance(m, omega), claim, approx,
                "a nakagami variance is omega - "
                "mean^2, since omega = E[X^2]",
                [(omega,
                  "omega quoted as the variance -- "
                  "omega is E[X^2]; variance = "
                  "E[X^2] - mean^2"),
                 (omega / m,
                  "omega/m quoted as the variance "
                  "-- that is the scale of X^2 "
                  "(X^2 is gamma with shape m and "
                  "scale omega/m), not the variance "
                  "of X"),
                 (math.sqrt(_variance(m, omega)),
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
                math.sqrt(_variance(m, omega)), claim,
                approx,
                "a nakagami sd is sqrt(omega - "
                "mean^2), always below sqrt(omega)",
                [(rms,
                  "sqrt(omega) quoted as the sd -- "
                  "that is the rms amplitude "
                  "sqrt(E[X^2]), not the sd"),
                 (_variance(m, omega),
                  "the variance quoted as the sd -- "
                  "take its square root")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"),
            _median(m, omega), claim, approx,
            "a nakagami median has no closed form; "
            "half the mass lies above it, and none "
            "below 0",
            [(rms,
              "sqrt(omega) quoted as the median -- "
              "sqrt(omega) is the rms amplitude; "
              "more than half the mass lies below "
              "it"),
             (_mode(m, omega),
              "the mode quoted as the median -- "
              "mode < median < mean for this "
              "right-skewed distribution"),
             (_mean(m, omega),
              "the mean quoted as the median -- "
              "mode < median < mean for this "
              "right-skewed distribution")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), _mode(m, omega),
            claim, approx,
            "a nakagami density peaks at x = "
            "sqrt(omega(2m-1)/(2m)) for m > 1/2 "
            "(at 0 for m <= 1/2)",
            [(rms,
              "sqrt(omega) quoted as the mode -- "
              "sqrt(omega) is the rms amplitude; "
              "the density peaks at "
              "sqrt(omega(2m-1)/(2m))"),
             (_mean(m, omega),
              "the mean quoted as the mode -- the "
              "right tail pulls the mean right "
              "of the peak"),
             (0.0 if m > 0.5 else None,
              "0 quoted as the mode -- the support "
              "starts at 0 but for m > 1/2 the "
              "density there is 0; it peaks at "
              "sqrt(omega(2m-1)/(2m))")])
    return results


def extract_nakagami(content: str) -> list[dict]:
    """Stated nakagami-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_nakagami(step.content)
        results.append({
            "step": step,
            "nakagami_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def nakagami(traces, *,
             agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong nakagami maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in NAKAGAMI_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "nakagami_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["nakagami_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["nakagami_claims_checked"] += checked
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
                "nakagami_claims_checked": checked,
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
        checked = agent["nakagami_claims_checked"]
        by_agent.append({
            **agent, "nakagami_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["nakagami_error_rate"] is None,
        -(a["nakagami_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_nakagami_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_nakagami_claims": steps_with_claims,
        "nakagami_claims_checked": claims_checked,
        "nakagami_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "nakagami_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated nakagami tail/point-probability, "
            "density, mean, variance, standard-"
            "deviation, median and mode claims in "
            "output steps are recomputed from m and "
            "omega stated with them -- so a nakagami "
            "distribution with m = 2 and omega = 9 "
            "has mode sqrt(omega(2m-1)/(2m)) = "
            "2.5981, median 2.7482, mean "
            "Gamma(m+1/2)/Gamma(m) * sqrt(omega/m) "
            "= 2.8200, variance omega - mean^2 = "
            "1.0478, sd 1.0236, P(X <= 3) = 0.5940 "
            "and f(3) = 0.3609, not mean "
            "sqrt(omega) = 3 (the rms amplitude), "
            "mean omega = 9 (E[X^2]), P(X <= "
            "sqrt(omega)) = 0.5, or variance "
            "omega = 9 (E[X^2] again). Conditional "
            "sentences are not parsed. The judge "
            "checks that numbers appear in "
            "evidence, never recomputes the "
            "incomplete-gamma CDF or the gamma-"
            "ratio mean, so wrong nakagami maths "
            "passes judging whenever its numbers "
            "are grounded -- judge_passed=true "
            "on a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero -- "
            "when none was stated."),
    }
