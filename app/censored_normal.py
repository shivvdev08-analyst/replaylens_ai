"""Censored normal audit: Y = clamp(X, a, b).

Unlike truncation (which discards mass
outside [a, b] and renormalises), censoring
piles that mass onto the bounds: atoms
P(Y = a) = Phi(alpha) and P(Y = b) =
1 - Phi(beta), alpha = (a - mu)/sigma,
beta = (b - mu)/sigma, with the plain
normal density between the bounds. Mean
a*Phi(alpha) + b*(1 - Phi(beta)) + mu*Z
+ sigma*(phi(alpha) - phi(beta)),
Z = Phi(beta) - Phi(alpha); variance from
E[Y^2] - mean^2 with the same atom terms.
Interior CDF is just Phi((x-mu)/sigma) --
no renormalising. Median is mu clamped
into [a, b]. mu = 1, sigma = 2 censored
to [0, 4]: P(Y = 0) = 0.3085, P(Y = 4) =
0.0668, mean 1.3370 (not the uncensored
mu = 1, not the truncated mean 1.7125),
variance 1.8136 (not sigma^2 = 4), sd
1.3467, median 1, P(Y <= 2) = 0.6915.
Interior points have P(Y = x) = 0; only
the bounds carry point mass. Sentence
must say censored normal distribution/
variable/distributed and state mu, sigma
and both bounds ([a, b], between a and b,
or lower/upper bound); bare
CensoredNormal(1, 2, 0, 4), plain normal,
truncated normal and conditional not
parsed; mode claims not checked (mixed
atom/density). "About" widens tolerance
to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

CENSORED_NORMAL_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_median",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bcensored[-\s]*normal(?:ly)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_MU_RE = re.compile(
    rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_SIGMA_RE = re.compile(
    rf"(?:\bsigma\b|σ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)

_BRACKET_RE = re.compile(
    rf"\[\s*(?P<a>{_NUM})\s*,\s*(?P<b>{_NUM})\s*\]")
_BETWEEN_RE = re.compile(
    rf"\bbetween\s+(?P<a>{_NUM})\s+and\s+(?P<b>{_NUM})",
    re.IGNORECASE)
_LOWER_RE = re.compile(
    rf"\blower\s+bound\s*(?:is|=|:)?\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_UPPER_RE = re.compile(
    rf"\bupper\s+bound\s*(?:is|=|:)?\s*(?P<value>{_NUM})",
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
            "wrong_probability", "wrong_median",
            "wrong_median"):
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


def _alpha_beta(mu, sigma, a, b):
    return (a - mu) / sigma, (b - mu) / sigma


def _z(mu, sigma, a, b):
    alpha, beta = _alpha_beta(mu, sigma, a, b)
    return _Phi(beta) - _Phi(alpha)


def _mean(mu, sigma, a, b):
    alpha, beta = _alpha_beta(mu, sigma, a, b)
    return (a * _Phi(alpha)
            + b * (1.0 - _Phi(beta))
            + mu * _z(mu, sigma, a, b)
            + sigma * (_phi(alpha) - _phi(beta)))


def _truncated_mean(mu, sigma, a, b):
    alpha, beta = _alpha_beta(mu, sigma, a, b)
    return mu + sigma * (_phi(alpha) - _phi(beta)) / _z(
        mu, sigma, a, b)


def _variance(mu, sigma, a, b):
    alpha, beta = _alpha_beta(mu, sigma, a, b)
    mean = _mean(mu, sigma, a, b)
    second = (
        a * a * _Phi(alpha)
        + b * b * (1.0 - _Phi(beta))
        + (mu * mu + sigma * sigma) * _z(mu, sigma, a, b)
        + sigma * ((mu + a) * _phi(alpha)
                   - (mu + b) * _phi(beta)))
    return second - mean * mean


def _truncated_variance(mu, sigma, a, b):
    alpha, beta = _alpha_beta(mu, sigma, a, b)
    z = _z(mu, sigma, a, b)
    return sigma * sigma * (
        1.0 + (alpha * _phi(alpha)
               - beta * _phi(beta)) / z
        - ((_phi(alpha) - _phi(beta)) / z) ** 2)


def _cdf(x, mu, sigma, a, b):
    """P(Y <= x): plain Phi inside, atoms at bounds."""
    if x < a:
        return 0.0
    if x >= b:
        return 1.0
    return _Phi((x - mu) / sigma)


def _density(x, mu, sigma, a, b):
    if x <= a or x >= b:
        return 0.0
    return _phi((x - mu) / sigma) / sigma


def _median(mu, sigma, a, b):
    """mu clamped into [a, b]."""
    return min(max(mu, a), b)


def _prob(op, x, mu, sigma, a, b):
    alpha, beta = _alpha_beta(mu, sigma, a, b)
    if op == "=":
        if x == a:
            return _Phi(alpha)
        if x == b:
            return 1.0 - _Phi(beta)
        return 0.0
    if op in ("<=", "≤"):
        return _cdf(x, mu, sigma, a, b)
    if op == "<":
        if x <= a:
            return 0.0
        if x > b:
            return 1.0
        return _Phi((x - mu) / sigma)
    if op in (">=", "≥"):
        if x <= a:
            return 1.0
        if x > b:
            return 0.0
        return 1.0 - _Phi((x - mu) / sigma)
    # op == ">"
    if x < a:
        return 1.0
    if x >= b:
        return 0.0
    return 1.0 - _Phi((x - mu) / sigma)


def _bounds(sentence):
    match = _BRACKET_RE.search(sentence) \
        or _BETWEEN_RE.search(sentence)
    if match is not None:
        return (_num(match.group("a")),
                _num(match.group("b")))
    lower = _LOWER_RE.search(sentence)
    upper = _UPPER_RE.search(sentence)
    if lower is not None and upper is not None:
        return (_num(lower.group("value")),
                _num(upper.group("value")))
    return None


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _MU_RE.search(sentence)
    sigma_match = _SIGMA_RE.search(sentence)
    bounds = _bounds(sentence)
    if mu_match is None or sigma_match is None \
            or bounds is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    mu = _num(mu_match.group("value"))
    sigma = _num(sigma_match.group("value"))
    a, b = bounds
    if sigma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"sigma = {_fmt(sigma)} is impossible: "
            "a censored normal sigma must be "
            "positive")]
    if a >= b:
        return [_issue(
            "invalid_configuration", claim,
            f"bounds [{_fmt(a)}, {_fmt(b)}] are "
            "impossible: a censored normal lower "
            "bound must be below its upper bound")]
    mean = _mean(mu, sigma, a, b)
    variance = _variance(mu, sigma, a, b)
    sd = math.sqrt(max(variance, 0.0))
    median = _median(mu, sigma, a, b)
    params = (f"mu = {_fmt(mu)}, sigma = {_fmt(sigma)} "
              f"on [{_fmt(a)}, {_fmt(b)}]")

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, mu, sigma, a, b)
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
            "censoring piles the outside mass "
            "onto the bounds, so P(Y = a) = "
            "Phi(alpha), P(Y = b) = 1 - Phi(beta) "
            "and the interior CDF is the plain "
            f"Phi((x-mu)/sigma), here {params}",
            [(_density(x, mu, sigma, a, b)
              if op == "=" and a < x < b else None,
              "the density quoted as a point "
              "probability -- interior points of "
              "a censored normal carry no point "
              "mass, only the bounds do"),
             (0.0 if op == "=" and x in (a, b) else None,
              "0 quoted as if continuous -- the "
              "bound carries an atom: all the "
              "mass beyond it piles up exactly "
              "there"),
             (((_Phi((x - mu) / sigma)
                - _Phi((a - mu) / sigma))
               / _z(mu, sigma, a, b))
              if op in ("<=", "≤", "<") and a < x < b
              else None,
              "the truncated-normal CDF quoted "
              "-- truncation discards and "
              "renormalises; censoring keeps "
              "the mass at the bounds, so the "
              "interior CDF stays Phi((x-mu)/sigma)"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        if _num(raw) < a or _num(raw) > b:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(_num(raw))} is "
                "impossible: it must lie inside "
                f"the bounds [{_fmt(a)}, {_fmt(b)}]"))
        else:
            _check(
                results, "wrong_mean", "the mean",
                raw, mean, claim, approx,
                "a censored normal mean is "
                "a*Phi(alpha) + b*(1-Phi(beta)) "
                "+ mu*Z + sigma*(phi(alpha) - "
                f"phi(beta)), here {params}",
                [(mu if a <= mu <= b else None,
                  "mu quoted as the mean -- that is "
                  "the uncensored normal mean; "
                  "piling the outside mass onto "
                  "the bounds shifts the mean"),
                 ((a + b) / 2.0,
                  "the midpoint of the bounds "
                  "quoted as the mean -- that is "
                  "the uniform mean, not the "
                  "censored normal mean"),
                 (_truncated_mean(mu, sigma, a, b),
                  "the truncated normal mean "
                  "quoted -- truncation discards "
                  "the outside mass, censoring "
                  "piles it onto the bounds"),
                 (median,
                  "the median quoted as the mean")])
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
                "a censored normal variance is "
                "E[Y^2] - mean^2 with atoms "
                "a^2*Phi(alpha) and "
                f"b^2*(1-Phi(beta)), here {params}",
                [(sigma * sigma,
                  "sigma^2 quoted as the variance -- "
                  "that is the uncensored normal "
                  "variance; clamping to the "
                  "bounds shrinks the spread"),
                 ((b - a) ** 2 / 12.0,
                  "(b-a)^2/12 quoted -- that is "
                  "the uniform variance on the "
                  "bounds, not the censored "
                  "normal variance"),
                 (_truncated_variance(mu, sigma, a, b),
                  "the truncated normal variance "
                  "quoted -- truncation discards "
                  "the outside mass, censoring "
                  "keeps it at the bounds"),
                 (mean,
                  "the mean quoted as the variance")])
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
                "a censored normal sd is the "
                "square root of its clamped "
                f"variance, here {params}",
                [(sigma,
                  "sigma quoted as the sd -- that "
                  "is the uncensored normal sd; "
                  "clamping shrinks the spread"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        if _num(raw) < a or _num(raw) > b:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                "impossible: it must lie inside "
                f"the bounds [{_fmt(a)}, {_fmt(b)}]"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a censored normal median is mu "
                "clamped into the bounds "
                f"[{_fmt(a)}, {_fmt(b)}], here {params}",
                [((a + b) / 2.0,
                  "the midpoint of the bounds "
                  "quoted as the median"),
                 (mean,
                  "the mean quoted as the median")])
    return results


def extract_censored_normal(content: str) -> list[dict]:
    """Stated censored normal claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_censored_normal(step.content)
        results.append({
            "step": step,
            "censored_normal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def censored_normal(traces, *,
                  agent_name: str | None = None,
                  tag: str | None = None,
                  limit: int = 10) -> dict:
    """Audit output steps for wrong censored normal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in CENSORED_NORMAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "censored_normal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["censored_normal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["censored_normal_claims_checked"] += checked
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
                "censored_normal_claims_checked": checked,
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
        checked = agent["censored_normal_claims_checked"]
        by_agent.append({
            **agent, "censored_normal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["censored_normal_error_rate"] is None,
        -(a["censored_normal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_censored_normal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_censored_normal_claims": steps_with_claims,
        "censored_normal_claims_checked": claims_checked,
        "censored_normal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "censored_normal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated censored normal probability, "
            "mean, variance, standard-deviation "
            "and median claims in output steps "
            "are recomputed from mu, sigma and "
            "the bounds stated with them -- "
            "censoring Y = clamp(X, a, b) piles "
            "the outside mass onto the bounds, "
            "so mu = 1, sigma = 2 on [0, 4] has "
            "P(Y = 0) = 0.3085, P(Y = 4) = "
            "0.0668, mean 1.3370, variance "
            "1.8136, median 1 and P(Y <= 2) = "
            "0.6915, not the uncensored mu = 1, "
            "sigma^2 = 4, the truncated mean "
            "1.7125 or a zero point mass at "
            "the bounds however grounded. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes Phi(alpha), so wrong "
            "censored normal maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on "
            "a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero "
            "-- when none was stated."),
    }
