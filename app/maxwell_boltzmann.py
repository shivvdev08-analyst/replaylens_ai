"""Maxwell-Boltzmann audit: the mean is 2a*sqrt(2/pi).

A Maxwell-Boltzmann variable with scale a lives on
[0, infinity): density sqrt(2/pi) x^2/a^3
exp(-x^2/(2a^2)) for x >= 0, else 0 -- it is the
speed (magnitude) of a 3-D Gaussian vector whose
components each have sd a, where Rayleigh is the
2-D version. Its centre measures split apart:
mode = a*sqrt(2) = 1.4142a, median = 1.5382a (no
closed form; found by bisection on the CDF),
mean = 2a*sqrt(2/pi) = 1.5958a, variance =
a^2(3pi - 8)/pi = 0.4535a^2, sd = 0.6734a, and
the rms speed sqrt(E[X^2]) = a*sqrt(3) = 1.7321a
is none of them. "Maxwell-Boltzmann distribution
with a = 2, so the mean is 2" passes judging
whenever 2 is grounded, even though a is not any
centre measure: the mode is 2.8284, the median
3.0763, the mean 3.1915, the variance 1.8141 (not
a^2 = 4, not 3a^2 = 12 which is E[X^2]), the sd
1.3469, P(X <= 2) = 0.1987 (not 0.5 -- a is not
the median; only 19.87% of the mass lies below
a), P(X <= mode) = 0.4276, f(2) = 0.2420, and
quoting that density as P(X = 2) confuses a
density with a point probability (always 0).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from a stated
in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(a <= 0, probability outside [0, 1],
negative variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "maxwell-boltzmann distribution"/"maxwellian
distribution" (etc.) and state a with the claim --
a bare Maxwell(a) is not parsed, because some
texts parameterise by temperature/mass instead,
and shifted/generalised forms are not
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

MAXWELL_BOLTZMANN_KINDS = (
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
    r"(?:maxwell[-\s]*boltzmann|maxwellian)[-\s]*"
    r"(?:distribution|distributed)",
    re.IGNORECASE)
_A_RES = (
    re.compile(
        rf"scale\s*(?:parameter\s*)?(?:a\s*)?"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"\ba\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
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


def _cdf(x, a):
    if x < 0:
        return 0.0
    return (math.erf(x / (a * math.sqrt(2.0)))
            - math.sqrt(2.0 / math.pi) * (x / a)
            * math.exp(-(x * x) / (2.0 * a * a)))


def _density(x, a):
    if x < 0:
        return 0.0
    return (math.sqrt(2.0 / math.pi) * x * x / (a ** 3)
            * math.exp(-(x * x) / (2.0 * a * a)))


def _mean(a):
    return 2.0 * a * math.sqrt(2.0 / math.pi)


def _variance(a):
    return a * a * (3.0 * math.pi - 8.0) / math.pi


def _mode(a):
    return a * math.sqrt(2.0)


def _median(a):
    # No closed form: bisect the CDF (monotone on
    # [0, infinity)); 1.5382a to 4 dp.
    lo, hi = 0.0, 10.0 * a
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _cdf(mid, a) < 0.5:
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
    a_match = _first(_A_RES, sentence)
    if a_match is None:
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
    a = _num(a_match.group("value"))
    if a <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"a = {_fmt(a)} is impossible: "
            "a is the scale and must be positive")]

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
            expected = _cdf(x, a)
        else:
            expected = 1.0 - _cdf(x, a)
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
            f"Maxwell-Boltzmann distribution with "
            f"a = {_fmt(a)}: P(X <= x) = "
            "erf(x/(a*sqrt(2))) - sqrt(2/pi)(x/a)"
            "exp(-x^2/(2a^2)) for x >= 0 (0 below "
            "0 -- the support starts at 0), so "
            "P(X <= a) = 0.1987, not 0.5",
            [(_density(x, a) if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - a) < 1e-9 and op != "="
              else None,
              "0.5 quoted at x = a -- a is not the "
              "median; only 19.87% of the mass lies "
              "below a and the median is 1.5382a"),
             (0.5 if abs(x - _mode(a)) < 1e-6
              and op != "=" else None,
              "0.5 quoted at the mode -- the mode "
              "a*sqrt(2) is the peak, not the median; "
              "42.76% of the mass lies below it"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the CDF and survival sum to 1")],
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
                f"{_fmt(_density(x, a))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, a), claim, approx,
            "a Maxwell-Boltzmann density is "
            "sqrt(2/pi) x^2/a^3 exp(-x^2/(2a^2)) "
            "for x >= 0 (0 below 0 and at x = 0), "
            "peaking at x = a*sqrt(2)",
            [(_cdf(x, a),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_density(_mode(a), a)
              if abs(x) < 1e-9 else None,
              "the peak density quoted at x = 0 -- "
              "the density at 0 is 0 (the x^2 factor); "
              "it peaks at the mode a*sqrt(2)")])
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), _mean(a),
            claim, approx,
            "a Maxwell-Boltzmann mean is "
            "2a*sqrt(2/pi) = 1.5958a: the right "
            "tail pulls the mean above the mode "
            "a*sqrt(2)",
            [(a,
              "a quoted as the mean -- a is only "
              "the scale (each Gaussian component's "
              "sd); the mean is 2a*sqrt(2/pi)"),
             (_mode(a),
              "the mode a*sqrt(2) quoted as the "
              "mean -- mode < median < mean for "
              "this right-skewed distribution"),
             (_median(a),
              "the median 1.5382a quoted as the "
              "mean -- mode < median < mean for "
              "this right-skewed distribution"),
             (a * math.sqrt(3.0),
              "a*sqrt(3) quoted as the mean -- "
              "that is the rms speed sqrt(E[X^2]), "
              "not E[X]; rms > mean whenever the "
              "variance is positive")])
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
                raw, _variance(a), claim, approx,
                "a Maxwell-Boltzmann variance is "
                "a^2(3pi - 8)/pi = 0.4535a^2",
                [(a * a,
                  "a^2 quoted as the variance -- "
                  "a^2 is the variance of each "
                  "underlying Gaussian component; the "
                  "speed's variance is "
                  "a^2(3pi - 8)/pi"),
                 (3.0 * a * a,
                  "3a^2 quoted as the variance -- "
                  "3a^2 is E[X^2] (the mean square "
                  "speed); variance = E[X^2] - "
                  "mean^2"),
                 (math.sqrt(_variance(a)),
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
                math.sqrt(_variance(a)), claim, approx,
                "a Maxwell-Boltzmann sd is "
                "a*sqrt((3pi - 8)/pi) = 0.6734a",
                [(a,
                  "a quoted as the sd -- a is the "
                  "scale (each Gaussian component's "
                  "sd); the speed's sd is 0.6734a"),
                 (_variance(a),
                  "the variance quoted as the sd -- "
                  "take its square root")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), _median(a),
            claim, approx,
            "a Maxwell-Boltzmann median is "
            "1.5382a (no closed form; half the "
            "mass lies above it, and none below 0)",
            [(a,
              "a quoted as the median -- only "
              "19.87% of the mass lies below a; "
              "the median is 1.5382a"),
             (_mode(a),
              "the mode a*sqrt(2) quoted as the "
              "median -- mode < median < mean "
              "for this right-skewed distribution"),
             (_mean(a),
              "the mean 2a*sqrt(2/pi) quoted as "
              "the median -- mode < median < mean "
              "for this right-skewed distribution")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), _mode(a), claim,
            approx,
            "a Maxwell-Boltzmann density peaks at "
            "x = a*sqrt(2); the density at 0 is 0",
            [(a,
              "a quoted as the mode -- a is only "
              "the scale; the density peaks at "
              "a*sqrt(2) (that is the Rayleigh "
              "mode, the 2-D version)"),
             (_mean(a),
              "the mean 2a*sqrt(2/pi) quoted as "
              "the mode -- the density peaks at "
              "a*sqrt(2); the right tail pulls "
              "the mean right of the peak"),
             (0.0,
              "0 quoted as the mode -- the support "
              "starts at 0 but the density there is "
              "0; it peaks at a*sqrt(2)")])
    return results


def extract_maxwell_boltzmann(content: str) -> list[dict]:
    """Stated Maxwell-Boltzmann claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_maxwell_boltzmann(step.content)
        results.append({
            "step": step,
            "maxwell_boltzmann_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def maxwell_boltzmann(traces, *,
             agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong Maxwell-Boltzmann maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in MAXWELL_BOLTZMANN_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "maxwell_boltzmann_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["maxwell_boltzmann_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["maxwell_boltzmann_claims_checked"] += checked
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
                "maxwell_boltzmann_claims_checked": checked,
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
        checked = agent["maxwell_boltzmann_claims_checked"]
        by_agent.append({
            **agent, "maxwell_boltzmann_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["maxwell_boltzmann_error_rate"] is None,
        -(a["maxwell_boltzmann_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_maxwell_boltzmann_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_maxwell_boltzmann_claims": steps_with_claims,
        "maxwell_boltzmann_claims_checked": claims_checked,
        "maxwell_boltzmann_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "maxwell_boltzmann_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Maxwell-Boltzmann tail/point-"
            "probability, density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from a stated with them -- so a "
            "Maxwell-Boltzmann distribution with "
            "a = 2 has mode a*sqrt(2) = 2.8284, "
            "median 1.5382a = 3.0763, mean "
            "2a*sqrt(2/pi) = 3.1915, variance "
            "a^2(3pi - 8)/pi = 1.8141, sd 1.3469, "
            "P(X <= 2) = 0.1987 and f(2) = 0.2420, "
            "not mean a = 2, P(X <= a) = 0.5, or "
            "variance a^2 = 4 (3a^2 = 12 is "
            "E[X^2], a*sqrt(3) the rms speed). A "
            "bare Maxwell(a) is not parsed, "
            "because some texts parameterise by "
            "temperature/mass, and shifted/"
            "generalised forms are not "
            "distinguished; conditional sentences "
            "are not parsed. The judge checks "
            "that numbers appear in evidence, "
            "never recomputes the erf CDF or "
            "2a*sqrt(2/pi), so wrong "
            "Maxwell-Boltzmann maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on a "
            "worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when "
            "none was stated."),
    }
