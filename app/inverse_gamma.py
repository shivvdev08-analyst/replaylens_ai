"""Inverse-gamma audit: moments need big alpha.

An inverse-gamma variable has shape alpha
and scale beta, support x > 0, density
beta^alpha/Gamma(alpha) * x^(-alpha-1) *
exp(-beta/x) and CDF Q(alpha, beta/x), the
regularized upper incomplete gamma (1/X is
Gamma with shape alpha and rate beta). The
heavy right tail means moments exist only
for large enough alpha: mean beta/(alpha-1)
only if alpha > 1, variance
beta^2/((alpha-1)^2*(alpha-2)) only if
alpha > 2, skewness 4*sqrt(alpha-2)/(alpha-3)
only if alpha > 3 -- a finite mean/variance/
skewness claim at or below those thresholds
is impossible, however grounded. Mode
beta/(alpha+1) and the median (located by
bisection on the CDF) always exist.
alpha = 5, beta = 4: mean 1 (not beta/alpha
= 0.8), variance 0.3333 (not (beta/alpha)^2
= 0.64), sd 0.5774, median 0.8564, mode
0.6667, skewness 3.4641 (not alpha = 5),
P(X <= 1) = 0.6288, P(X <= 4) = 0.9963,
density at 1 is 0.7815. Sentence must say
inverse-gamma / inverse gamma distribution/
variable/distributed and state alpha and
beta; bare InverseGamma(5, 4), plain gamma
and conditional not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .chi_square import _gamma_p_series, _gamma_q_fraction
from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

INVERSE_GAMMA_KINDS = (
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
    r"\binverse[-\s]+gamma(?:ly)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_ALPHA_RE = re.compile(
    rf"(?:\balpha\b|α)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_BETA_RE = re.compile(
    rf"(?:\bbeta\b|β)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)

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


def _gamma_p(a, z):
    """Regularized lower incomplete gamma P(a, z):
    series below a + 1, continued fraction for the
    upper tail above it (no scipy)."""
    if z <= 0:
        return 0.0
    if z < a + 1.0:
        return _gamma_p_series(a, z)
    return 1.0 - _gamma_q_fraction(a, z)


def _gamma_q(a, z):
    """Regularized upper incomplete gamma Q(a, z)."""
    if z <= 0:
        return 1.0
    if z < a + 1.0:
        return 1.0 - _gamma_p_series(a, z)
    return _gamma_q_fraction(a, z)


def _cdf(x, alpha, beta):
    if x <= 0:
        return 0.0
    return _gamma_q(alpha, beta / x)


def _density(x, alpha, beta):
    if x <= 0:
        return 0.0
    return math.exp(
        alpha * math.log(beta) - math.lgamma(alpha)
        - (alpha + 1.0) * math.log(x) - beta / x)


def _median(alpha, beta):
    lo, hi = 0.0, max(beta, beta / (alpha + 1.0))
    while _cdf(hi, alpha, beta) < 0.5:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _cdf(mid, alpha, beta) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _prob(op, x, alpha, beta):
    if op == "=":
        return 0.0
    cdf = _cdf(x, alpha, beta)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    alpha_match = _ALPHA_RE.search(sentence)
    beta_match = _BETA_RE.search(sentence)
    if alpha_match is None or beta_match is None:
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
    alpha = _num(alpha_match.group("value"))
    beta = _num(beta_match.group("value"))
    if alpha <= 0 or beta <= 0:
        bad = "alpha" if alpha <= 0 else "beta"
        value = alpha if alpha <= 0 else beta
        return [_issue(
            "invalid_configuration", claim,
            f"{bad} = {_fmt(value)} is impossible: "
            "inverse-gamma shape alpha and "
            "scale beta must be positive")]
    # Moments exist only above alpha thresholds;
    # mode and median always exist.
    mean = beta / (alpha - 1.0) if alpha > 1 else None
    variance = (beta * beta
                / ((alpha - 1.0) ** 2 * (alpha - 2.0))
                if alpha > 2 else None)
    sd = math.sqrt(variance) if variance is not None else None
    median = _median(alpha, beta)
    mode = beta / (alpha + 1.0)
    skewness = (4.0 * math.sqrt(alpha - 2.0) / (alpha - 3.0)
                if alpha > 3 else None)
    params = (f"alpha = {_fmt(alpha)}, "
              f"beta = {_fmt(beta)}")

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, alpha, beta)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        # Plain-gamma trap: 1/X is Gamma(shape
        # alpha, rate beta), so the inverse-gamma
        # CDF is Q(alpha, beta/x) -- quoting the
        # plain gamma CDF P(alpha, beta*x) at x
        # forgets both the reciprocal and the
        # upper tail.
        gamma_cdf = (_gamma_p(alpha, beta * x)
                     if x > 0 else None)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "an inverse-gamma CDF is "
            "Q(alpha, beta/x), the regularized "
            "upper incomplete gamma, for x > 0 "
            f"(0 at or below 0), here {params}",
            [(_density(x, alpha, beta)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- an inverse-gamma "
              "is continuous, so P(X = x) = 0 at "
              "every point"),
             (gamma_cdf if op in ("<=", "≤", "<")
              else None,
              "the plain gamma CDF P(alpha, "
              "beta*x) quoted -- 1/X is Gamma"
              "(shape alpha, rate beta), so "
              "P(X <= x) = Q(alpha, beta/x), "
              "the upper tail at beta/x"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        if mean is None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite mean of {_fmt(_num(raw))} "
                "is impossible: an inverse-gamma "
                "mean beta/(alpha-1) exists only "
                f"for alpha > 1, here {params} -- "
                "the right tail is too heavy, so "
                "the mean does not exist (the mode "
                "and median still do)"))
        else:
            _check(
                results, "wrong_mean", "the mean",
                raw, mean, claim, approx,
                "an inverse-gamma mean is "
                "beta/(alpha-1) (alpha > 1), "
                f"here {params}",
                [(beta / alpha,
                  "beta/alpha quoted as the mean "
                  "-- the inverse-gamma mean is "
                  "beta/(alpha-1), not beta/alpha"),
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
        elif variance is None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite variance of "
                f"{_fmt(_num(raw))} is impossible: "
                "an inverse-gamma variance "
                "beta^2/((alpha-1)^2*(alpha-2)) "
                "exists only for alpha > 2, here "
                f"{params} -- the right tail is "
                "too heavy, so the variance does "
                "not exist"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "an inverse-gamma variance is "
                "beta^2/((alpha-1)^2*(alpha-2)) "
                f"(alpha > 2), here {params}",
                [((beta / alpha) ** 2,
                  "(beta/alpha)^2 quoted as the "
                  "variance -- the true variance "
                  "is beta^2/((alpha-1)^2*"
                  "(alpha-2))"),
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
        elif sd is None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "an inverse-gamma sd exists only "
                "for alpha > 2 (it is the square "
                "root of beta^2/((alpha-1)^2*"
                f"(alpha-2))), here {params} -- "
                "the right tail is too heavy, so "
                "the sd does not exist"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation",
                raw, sd, claim, approx,
                "an inverse-gamma sd is "
                "beta/((alpha-1)*sqrt(alpha-2)) "
                f"(alpha > 2), here {params}",
                [(beta / alpha,
                  "beta/alpha quoted as the sd -- "
                  "the true sd is beta/((alpha-1)"
                  "*sqrt(alpha-2))"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, median, claim, approx,
            "an inverse-gamma median solves "
            "Q(alpha, beta/x) = 0.5 (located by "
            f"bisection on the CDF), here {params}",
            [(mean if mean is not None
              and mean != median else None,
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
            "an inverse-gamma mode is "
            f"beta/(alpha+1), here {params}",
            [(mean if mean is not None
              and mean != mode else None,
              "the mean quoted as the mode"),
             (median if median != mode else None,
              "the median quoted as the mode")])
    if skewness_match is not None:
        raw = skewness_match.group("value")
        if skewness is None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite skewness of "
                f"{_fmt(_num(raw))} is impossible: "
                "an inverse-gamma skewness "
                "4*sqrt(alpha-2)/(alpha-3) exists "
                "only for alpha > 3, here "
                f"{params} -- the right tail is "
                "too heavy, so the skewness does "
                "not exist"))
        else:
            _check(
                results, "wrong_skewness", "the skewness",
                raw, skewness, claim, approx,
                "an inverse-gamma skewness is "
                "4*sqrt(alpha-2)/(alpha-3) "
                f"(alpha > 3), here {params}",
                [(alpha if alpha != skewness else None,
                  "alpha quoted as the skewness -- "
                  "alpha is the shape; skewness is "
                  "4*sqrt(alpha-2)/(alpha-3)"),
                 (0.0,
                  "zero skewness quoted -- an "
                  "inverse-gamma with alpha > 3 "
                  "is right-skewed")])
    return results


def extract_inverse_gamma(content: str) -> list[dict]:
    """Stated inverse-gamma claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_inverse_gamma(step.content)
        results.append({
            "step": step,
            "inverse_gamma_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def inverse_gamma(traces, *,
                  agent_name: str | None = None,
                  tag: str | None = None,
                  limit: int = 10) -> dict:
    """Audit output steps for wrong inverse-gamma maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in INVERSE_GAMMA_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "inverse_gamma_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["inverse_gamma_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["inverse_gamma_claims_checked"] += checked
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
                "inverse_gamma_claims_checked": checked,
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
        checked = agent["inverse_gamma_claims_checked"]
        by_agent.append({
            **agent, "inverse_gamma_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["inverse_gamma_error_rate"] is None,
        -(a["inverse_gamma_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_inverse_gamma_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_inverse_gamma_claims": steps_with_claims,
        "inverse_gamma_claims_checked": claims_checked,
        "inverse_gamma_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "inverse_gamma_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated inverse-gamma probability, "
            "mean, variance, standard-deviation, "
            "median, mode and skewness claims in "
            "output steps are recomputed from alpha "
            "and beta stated with them -- moments "
            "exist only for large enough alpha, so "
            "alpha = 5, beta = 4 has mean 1, "
            "median 0.8564, mode 0.6667, variance "
            "0.3333, sd 0.5774, skewness 3.4641, "
            "P(X <= 1) = 0.6288 and P(X <= 4) = "
            "0.9963, not beta/alpha = 0.8 as the "
            "mean or sd, (beta/alpha)^2 = 0.64 as "
            "the variance, alpha as the skewness, "
            "the plain gamma CDF P(alpha, beta*x) "
            "or a finite mean at alpha <= 1, "
            "variance/sd at alpha <= 2 or "
            "skewness at alpha <= 3 however "
            "grounded. Conditional sentences are "
            "not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes the inverse-gamma CDF "
            "Q(alpha, beta/x), so wrong "
            "inverse-gamma maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
