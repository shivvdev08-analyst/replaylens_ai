"""Generalized normal audit: alpha is not the sd.

A generalized normal (exponential power)
variable has density
beta/(2*alpha*Gamma(1/beta)) *
exp(-(|x-mu|/alpha)^beta), with location
mu, scale alpha and shape beta. It is
symmetric about mu, so mean = median =
mode = mu, but alpha is only a scale:
variance = alpha^2 * Gamma(3/beta) /
Gamma(1/beta). beta = 1 is Laplace with
scale alpha (variance 2*alpha^2); beta = 2
is normal with sigma = alpha/sqrt(2)
(variance alpha^2/2). The CDF uses the
regularized lower incomplete gamma
P(1/beta, (|x-mu|/alpha)^beta), halved on
each side of mu. mu = 1, alpha = 2,
beta = 4: variance 1.3520 (not alpha^2 =
4, not the plain-normal alpha^2/2 = 2,
not the Laplace 2*alpha^2 = 8), sd
1.1627 (not alpha = 2), mean/median/mode
1, P(X <= 1) = 0.5, P(X <= 3) = 0.9660
(not the plain-normal-with-sigma-alpha
0.8413). Sentence must say generalized
normal / exponential power distribution/
variable/distributed and state mu, alpha
and beta; bare GeneralizedNormal(1, 2, 4),
plain normal, Laplace and conditional
not parsed. "About" widens tolerance
to 5%.
"""
from __future__ import annotations

import math
import re
from statistics import NormalDist

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

GENERALIZED_NORMAL_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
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
    r"\b(?:generalized[-\s]*normal|exponential[-\s]*power)"
    r"(?:ly)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_MU_RE = re.compile(
    rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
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


def _gammainc_lower_reg(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x).

    Series expansion for x < a + 1, continued
    fraction for the complement Q(a, x)
    otherwise (Numerical Recipes gammp/gammq).
    Stdlib only -- no scipy.
    """
    if x <= 0.0:
        return 0.0
    log_prefactor = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        # Series: P = e^(-x + a ln x - ln Gamma(a))
        #             * sum_{n} x^n / (a(a+1)...(a+n))
        term = 1.0 / a
        total = term
        n = 1
        while n < 10000:
            term *= x / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
            n += 1
        return min(max(total * math.exp(log_prefactor),
                       0.0), 1.0)
    # Continued fraction (modified Lentz) for Q.
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b != 0.0 else 1.0 / tiny
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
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
    q = math.exp(log_prefactor) * h
    return min(max(1.0 - q, 0.0), 1.0)


def _variance(alpha, beta):
    return (alpha * alpha
            * math.gamma(3.0 / beta)
            / math.gamma(1.0 / beta))


def _cdf(x, mu, alpha, beta):
    if x == mu:
        return 0.5
    p = _gammainc_lower_reg(
        1.0 / beta, (abs(x - mu) / alpha) ** beta)
    if x > mu:
        return 0.5 + 0.5 * p
    return 0.5 - 0.5 * p


def _density(x, mu, alpha, beta):
    return (beta / (2.0 * alpha * math.gamma(1.0 / beta))
            * math.exp(-(abs(x - mu) / alpha) ** beta))


def _prob(op, x, mu, alpha, beta):
    if op == "=":
        return 0.0
    cdf = _cdf(x, mu, alpha, beta)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _laplace_cdf(x, mu, alpha):
    if x < mu:
        return 0.5 * math.exp((x - mu) / alpha)
    return 1.0 - 0.5 * math.exp(-(x - mu) / alpha)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _MU_RE.search(sentence)
    alpha_match = _ALPHA_RE.search(sentence)
    beta_match = _BETA_RE.search(sentence)
    if (mu_match is None or alpha_match is None
            or beta_match is None):
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    mu = _num(mu_match.group("value"))
    alpha = _num(alpha_match.group("value"))
    beta = _num(beta_match.group("value"))
    if alpha <= 0 or beta <= 0:
        bad = "alpha" if alpha <= 0 else "beta"
        value = alpha if alpha <= 0 else beta
        return [_issue(
            "invalid_configuration", claim,
            f"{bad} = {_fmt(value)} is impossible: "
            "generalized normal scale alpha and "
            "shape beta must be positive")]
    variance = _variance(alpha, beta)
    sd = math.sqrt(max(variance, 0.0))
    params = (f"mu = {_fmt(mu)}, alpha = {_fmt(alpha)}, "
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
        expected = _prob(op, x, mu, alpha, beta)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        # Plain-normal trap: sigma = alpha. At
        # beta = 2 the true sigma is alpha/sqrt(2),
        # so this is wrong there too. Laplace trap
        # only when beta != 1 (it is exact then).
        plain = NormalDist(mu, alpha).cdf(x)
        if op in (">=", "≥", ">"):
            plain = 1.0 - plain
        laplace = _laplace_cdf(x, mu, alpha)
        if op in (">=", "≥", ">"):
            laplace = 1.0 - laplace
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a generalized normal CDF is 1/2 +/- "
            "(1/2)*P(1/beta, (|x-mu|/alpha)^beta) "
            "with P the regularized lower "
            f"incomplete gamma, here {params}",
            [(_density(x, mu, alpha, beta)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a generalized normal "
              "is continuous, so P(X = x) = 0 at "
              "every point"),
             (plain if op != "=" else None,
              "the plain-normal CDF with sigma = "
              "alpha quoted -- alpha is only a "
              "scale; beta sets the shape (beta = 2 "
              "is normal with sigma = alpha/sqrt(2), "
              "beta = 1 is Laplace)"),
             (laplace if op != "=" and beta != 1.0
              else None,
              "the Laplace CDF quoted -- that is "
              "only the beta = 1 case"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        _check(
            results, "wrong_mean", "the mean",
            raw, mu, claim, approx,
            "a generalized normal is symmetric "
            f"about mu, so the mean is mu, here {params}",
            [(alpha if alpha != mu else None,
              "alpha quoted as the mean -- alpha "
              "is the scale, the mean is mu"),
             (beta if beta != mu else None,
              "beta quoted as the mean -- beta "
              "is the shape, the mean is mu"),
             (variance,
              "the variance quoted as the mean")])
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
                "a generalized normal variance is "
                "alpha^2 * Gamma(3/beta) / "
                f"Gamma(1/beta), here {params}",
                [(alpha * alpha,
                  "alpha^2 quoted as the variance -- "
                  "alpha is only a scale; the "
                  "Gamma(3/beta)/Gamma(1/beta) factor "
                  "is missing"),
                 (alpha * alpha / 2.0 if beta != 2.0
                  else None,
                  "alpha^2/2 quoted as the variance "
                  "-- that is only the beta = 2 "
                  "(plain normal, sigma = "
                  "alpha/sqrt(2)) case"),
                 (2.0 * alpha * alpha if beta != 1.0
                  else None,
                  "2*alpha^2 quoted as the variance "
                  "-- that is only the beta = 1 "
                  "(Laplace) case"),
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
                "a generalized normal sd is alpha * "
                "sqrt(Gamma(3/beta) / Gamma(1/beta)), "
                f"here {params}",
                [(alpha,
                  "alpha quoted as the sd -- alpha "
                  "is only a scale; beta decides how "
                  "much of it is spread"),
                 (alpha / math.sqrt(2.0) if beta != 2.0
                  else None,
                  "alpha/sqrt(2) quoted as the sd -- "
                  "that is only the beta = 2 (plain "
                  "normal) case"),
                 (alpha * math.sqrt(2.0) if beta != 1.0
                  else None,
                  "alpha*sqrt(2) quoted as the sd "
                  "-- that is only the beta = 1 "
                  "(Laplace) case"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, mu, claim, approx,
            "a generalized normal is symmetric "
            f"about mu, so the median is mu, here {params}",
            [(alpha if alpha != mu else None,
              "alpha quoted as the median -- "
              "alpha is the scale, the median "
              "is mu"),
             (beta if beta != mu else None,
              "beta quoted as the median -- beta "
              "is the shape, the median is mu")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mu, claim, approx,
            "a generalized normal density peaks "
            f"at mu itself, here {params}",
            [(alpha if alpha != mu else None,
              "alpha quoted as the mode -- alpha "
              "is the scale, the mode is mu"),
             (beta if beta != mu else None,
              "beta quoted as the mode -- beta "
              "is the shape, the mode is mu")])
    return results


def extract_generalized_normal(content: str) -> list[dict]:
    """Stated generalized normal claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_generalized_normal(step.content)
        results.append({
            "step": step,
            "generalized_normal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def generalized_normal(traces, *,
                       agent_name: str | None = None,
                       tag: str | None = None,
                       limit: int = 10) -> dict:
    """Audit output steps for wrong generalized normal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in GENERALIZED_NORMAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "generalized_normal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["generalized_normal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["generalized_normal_claims_checked"] += checked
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
                "generalized_normal_claims_checked": checked,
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
        checked = agent["generalized_normal_claims_checked"]
        by_agent.append({
            **agent, "generalized_normal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["generalized_normal_error_rate"] is None,
        -(a["generalized_normal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_generalized_normal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_generalized_normal_claims": steps_with_claims,
        "generalized_normal_claims_checked": claims_checked,
        "generalized_normal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "generalized_normal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated generalized normal (exponential "
            "power) probability, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from mu, alpha and beta stated with "
            "them -- alpha is only a scale, so "
            "mu = 1, alpha = 2, beta = 4 has mean/"
            "median/mode 1, variance 1.3520, sd "
            "1.1627 and P(X <= 3) = 0.9660, not "
            "alpha^2 = 4, the plain-normal "
            "alpha^2/2 = 2, the Laplace 2*alpha^2 "
            "= 8 or alpha = 2 as the sd however "
            "grounded. beta = 1 is Laplace, "
            "beta = 2 is normal with sigma = "
            "alpha/sqrt(2). Conditional sentences "
            "are not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes the incomplete-gamma CDF, "
            "so wrong generalized normal maths "
            "passes judging whenever its numbers "
            "are grounded -- judge_passed=true on "
            "a worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when none "
            "was stated."),
    }
