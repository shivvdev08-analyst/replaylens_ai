"""Skew-normal audit: xi is not the mean.

A skew-normal has location xi, scale
omega > 0 and shape alpha, with
delta = alpha/sqrt(1 + alpha^2). Mean
xi + omega*delta*sqrt(2/pi) -- shifted
from xi towards the sign of alpha --
variance omega^2*(1 - 2*delta^2/pi),
sd its square root, and skewness
((4-pi)/2)*(delta*sqrt(2/pi))^3 /
(1 - 2*delta^2/pi)^1.5, bounded by about
+/-0.995 however large alpha grows.
Density f(x) = (2/omega)*phi(z)*Phi(alpha*z)
with z = (x-xi)/omega. The CDF has no
elementary form (it needs Owen's T), so
it is computed here by numeric
integration of the density in z;
P(X <= xi) = 0.5 - arctan(alpha)/pi.
xi = 1, omega = 2, alpha = 4: delta
0.9701, mean 2.5481 (not xi = 1), variance
1.6033 (not omega^2 = 4), sd 1.2662 (not
omega = 2), skewness 0.7844 (not alpha =
4), P(X <= 1) = 0.0780 (not the plain
normal 0.5), P(X <= 3) = 0.6827. Median
and mode have no closed form, so median/
mode claims are not checked. Sentence
must say skew-normal/skew normal/skewed
normal distribution/variable/distributed
and state xi, omega and alpha; bare
SkewNormal(1, 2, 4), plain normal,
lognormal and conditional not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

SKEW_NORMAL_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_skewness",
    "invalid_configuration")

# Supremum of |skewness| as |alpha| -> infinity.
_MAX_SKEWNESS = 0.9953

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bskew(?:ed)?[-\s]*normal(?:ly)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_XI_RE = re.compile(
    rf"(?:\bxi\b|ξ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_OMEGA_RE = re.compile(
    rf"(?:\bomega\b|ω)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_ALPHA_RE = re.compile(
    rf"(?:\balpha\b|α)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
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
    if not approx and kind in (
            "wrong_probability", "wrong_skewness"):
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


def _phi(z: float) -> float:
    return math.exp(-z * z / 2.0) / math.sqrt(2.0 * math.pi)


def _Phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _delta(alpha):
    return alpha / math.sqrt(1.0 + alpha * alpha)


def _mean(xi, omega, alpha):
    return xi + omega * _delta(alpha) * math.sqrt(2.0 / math.pi)


def _variance(omega, alpha):
    delta = _delta(alpha)
    return omega * omega * (1.0 - 2.0 * delta * delta / math.pi)


def _skewness(alpha):
    delta = _delta(alpha)
    scaled = delta * math.sqrt(2.0 / math.pi)
    return (((4.0 - math.pi) / 2.0) * scaled ** 3
            / (1.0 - 2.0 * delta * delta / math.pi) ** 1.5)


def _density(x, xi, omega, alpha):
    z = (x - xi) / omega
    return (2.0 / omega) * _phi(z) * _Phi(alpha * z)


def _cdf_z(z, alpha):
    """P(Z <= z) by adaptive Simpson on 2*phi(t)*Phi(alpha*t).

    No elementary CDF exists (Owen's T); the
    integrand is bounded by 2*phi(t), so the
    tails beyond +/-12 contribute nothing at
    the precision claims are stated to.
    """
    if z <= -12.0:
        return 0.0
    if z >= 12.0:
        return 1.0

    def f(t):
        return 2.0 * _phi(t) * _Phi(alpha * t)

    def simpson(a, b, fa, fm, fb):
        return (b - a) * (fa + 4.0 * fm + fb) / 6.0

    def recurse(a, b, eps, whole, fa, fm, fb, depth):
        m = 0.5 * (a + b)
        lm, rm = 0.5 * (a + m), 0.5 * (m + b)
        flm, frm = f(lm), f(rm)
        left = simpson(a, m, fa, flm, fm)
        right = simpson(m, b, fm, frm, fb)
        delta = left + right - whole
        if depth <= 0 or abs(delta) <= 15.0 * eps:
            return left + right + delta / 15.0
        return (recurse(a, m, eps / 2.0, left,
                        fa, flm, fm, depth - 1)
                + recurse(m, b, eps / 2.0, right,
                          fm, frm, fb, depth - 1))

    lo = -12.0
    flo, fhi = f(lo), f(z)
    fmid = f(0.5 * (lo + z))
    whole = simpson(lo, z, flo, fmid, fhi)
    return min(1.0, max(0.0, recurse(
        lo, z, 1e-10, whole, flo, fmid, fhi, 20)))


def _prob(op, x, xi, omega, alpha):
    if op == "=":
        return 0.0
    cdf = _cdf_z((x - xi) / omega, alpha)
    if op in ("<=", "≤", "<"):
        return cdf
    # op in (">=", "≥", ">"): continuous, so the
    # strict and non-strict tails coincide.
    return 1.0 - cdf


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    xi_match = _XI_RE.search(sentence)
    omega_match = _OMEGA_RE.search(sentence)
    alpha_match = _ALPHA_RE.search(sentence)
    if (xi_match is None or omega_match is None
            or alpha_match is None):
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    skewness_match = _SKEWNESS_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and skewness_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    xi = _num(xi_match.group("value"))
    omega = _num(omega_match.group("value"))
    alpha = _num(alpha_match.group("value"))
    if omega <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"omega = {_fmt(omega)} is impossible: "
            "a skew-normal scale omega must be "
            "positive")]
    delta = _delta(alpha)
    mean = _mean(xi, omega, alpha)
    variance = _variance(omega, alpha)
    sd = math.sqrt(max(variance, 0.0))
    skewness = _skewness(alpha)
    params = (f"xi = {_fmt(xi)}, omega = {_fmt(omega)}, "
              f"alpha = {_fmt(alpha)}")

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, xi, omega, alpha)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        z = (x - xi) / omega
        plain = (_Phi(z) if op in ("<=", "≤", "<")
                 else 1.0 - _Phi(z)
                 if op in (">=", "≥", ">") else None)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a skew-normal CDF has no elementary "
            "form -- it is the integral of "
            "(2/omega)*phi(z)*Phi(alpha*z), with "
            "P(X <= xi) = 0.5 - arctan(alpha)/pi, "
            f"here {params}",
            [(_density(x, xi, omega, alpha)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a skew-normal is "
              "continuous, so P(X = x) = 0 at "
              "every point"),
             (0.5 if x == xi and op != "=" else None,
              "0.5 quoted as if xi were the "
              "midpoint -- that is the plain "
              "normal value; skewness shifts "
              "the mass, so P(X <= xi) = "
              "0.5 - arctan(alpha)/pi"),
             (plain,
              "the plain-normal CDF "
              "Phi((x-xi)/omega) quoted -- that "
              "ignores the shape alpha entirely"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        direction = ("above" if alpha > 0 else "below")
        _check(
            results, "wrong_mean", "the mean",
            raw, mean, claim, approx,
            "a skew-normal mean is xi + "
            "omega*delta*sqrt(2/pi) with delta = "
            f"alpha/sqrt(1+alpha^2), here {params}",
            [(xi if alpha != 0 else None,
              "xi quoted as the mean -- xi is "
              "only the location; the shape "
              f"alpha shifts the mean {direction} "
              "xi"),
             (variance,
              "the variance quoted as the mean"),
             (sd,
              "the standard deviation quoted "
              "as the mean")])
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
                "a skew-normal variance is "
                "omega^2*(1 - 2*delta^2/pi) with "
                "delta = alpha/sqrt(1+alpha^2), "
                f"here {params}",
                [(omega * omega if alpha != 0 else None,
                  "omega^2 quoted as the variance "
                  "-- that is the plain normal "
                  "variance; skewness shrinks the "
                  "spread by the factor "
                  "(1 - 2*delta^2/pi)"),
                 (mean,
                  "the mean quoted as the variance"),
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
                "a skew-normal sd is the square "
                "root of omega^2*(1 - 2*delta^2/pi), "
                f"here {params}",
                [(omega if alpha != 0 else None,
                  "omega quoted as the sd -- omega "
                  "is only the scale; skewness "
                  "shrinks the sd below it"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if skewness_match is not None:
        raw = skewness_match.group("value")
        if abs(_num(raw)) > _MAX_SKEWNESS:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a skewness of {_fmt(_num(raw))} is "
                "impossible: skew-normal skewness "
                "is bounded by about +/-0.995 "
                "however large alpha grows"))
        else:
            _check(
                results, "wrong_skewness", "the skewness",
                raw, skewness, claim, approx,
                "skew-normal skewness is "
                "((4-pi)/2)*(delta*sqrt(2/pi))^3 / "
                "(1 - 2*delta^2/pi)^1.5 with delta = "
                f"alpha/sqrt(1+alpha^2), here {params}",
                [(alpha,
                  "alpha quoted as the skewness -- "
                  "alpha is the shape parameter; "
                  "the skewness itself is bounded "
                  "by about +/-0.995"),
                 (delta,
                  "delta quoted as the skewness -- "
                  "delta = alpha/sqrt(1+alpha^2) "
                  "feeds the skewness formula, it "
                  "is not the skewness"),
                 (0.0 if alpha != 0 else None,
                  "0 quoted as if symmetric -- "
                  "that is the plain normal "
                  "skewness; a nonzero alpha "
                  "skews the distribution"),
                 (-skewness if skewness != 0 else None,
                  "the skewness with the wrong "
                  "sign -- it takes the sign of "
                  "alpha")])
    return results


def extract_skew_normal(content: str) -> list[dict]:
    """Stated skew-normal claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_skew_normal(step.content)
        results.append({
            "step": step,
            "skew_normal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def skew_normal(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong skew-normal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in SKEW_NORMAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "skew_normal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["skew_normal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["skew_normal_claims_checked"] += checked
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
                "skew_normal_claims_checked": checked,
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
        checked = agent["skew_normal_claims_checked"]
        by_agent.append({
            **agent, "skew_normal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["skew_normal_error_rate"] is None,
        -(a["skew_normal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_skew_normal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_skew_normal_claims": steps_with_claims,
        "skew_normal_claims_checked": claims_checked,
        "skew_normal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "skew_normal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated skew-normal probability, "
            "mean, variance, standard-deviation "
            "and skewness claims in output steps "
            "are recomputed from xi, omega and "
            "alpha stated with them -- xi is "
            "only the location, so xi = 1, "
            "omega = 2, alpha = 4 has mean "
            "2.5481, variance 1.6033, sd 1.2662, "
            "skewness 0.7844 and P(X <= 1) = "
            "0.0780, not xi = 1, omega^2 = 4, "
            "omega = 2, alpha = 4 or the plain "
            "normal 0.5 however grounded. The "
            "CDF is integrated numerically (no "
            "elementary form); median and mode "
            "claims are not checked (no closed "
            "form). Conditional sentences are "
            "not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes delta, so wrong "
            "skew-normal maths passes judging "
            "whenever its numbers are grounded "
            "-- judge_passed=true on a worst "
            "step is exactly that case. Correct "
            "claims are counted, so the rate "
            "is null -- not zero -- when none "
            "was stated."),
    }
