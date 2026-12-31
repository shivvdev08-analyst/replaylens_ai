"""Truncated normal audit: N(mu, sigma^2) on [a, b].

Unlike the folded normal (which reflects
negative mass up), truncation discards the
mass outside [a, b] and renormalises by
Z = Phi(beta) - Phi(alpha), alpha =
(a - mu)/sigma, beta = (b - mu)/sigma.
Mean mu + sigma*(phi(alpha) - phi(beta))/Z,
variance sigma^2*(1 + (alpha*phi(alpha)
- beta*phi(beta))/Z
- ((phi(alpha) - phi(beta))/Z)^2), CDF
(Phi((x-mu)/sigma) - Phi(alpha))/Z clipped
to [a, b], median by bisection, mode mu
clamped into [a, b]. mu = 1, sigma = 2 on
[0, 4]: Z = 0.6247, mean 1.7125 (not the
untruncated mu = 1), variance 1.1210 (not
sigma^2 = 4), sd 1.0588, median 1.6155
(not mu), mode 1, P(X <= 2) = 0.6130 (not
the unnormalised Phi(0.5) = 0.6915).
Continuous: P(X = x) = 0; density at mu is
0.3193, not a point probability. Sentence
must say truncated normal distribution/
variable/distributed and state mu, sigma
and both bounds ([a, b], between a and b,
or lower/upper bound); bare
TruncatedNormal(1, 2, 0, 4), plain normal
and conditional not parsed; density
claims not checked. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

TRUNCATED_NORMAL_KINDS = (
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
    r"\btruncated[-\s]*normal(?:ly)?[-\s]*"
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
    if not approx and kind in (
            "wrong_probability", "wrong_median",
            "wrong_mode"):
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
    return mu + sigma * (_phi(alpha) - _phi(beta)) / _z(
        mu, sigma, a, b)


def _variance(mu, sigma, a, b):
    alpha, beta = _alpha_beta(mu, sigma, a, b)
    z = _z(mu, sigma, a, b)
    return sigma * sigma * (
        1.0 + (alpha * _phi(alpha)
               - beta * _phi(beta)) / z
        - ((_phi(alpha) - _phi(beta)) / z) ** 2)


def _cdf(x, mu, sigma, a, b):
    """P(X <= x), renormalised and clipped to [a, b]."""
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    alpha, _ = _alpha_beta(mu, sigma, a, b)
    return (_Phi((x - mu) / sigma) - _Phi(alpha)) / _z(
        mu, sigma, a, b)


def _density(x, mu, sigma, a, b):
    if x < a or x > b:
        return 0.0
    return _phi((x - mu) / sigma) / (
        sigma * _z(mu, sigma, a, b))


def _median(mu, sigma, a, b):
    lo, hi = a, b
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if _cdf(mid, mu, sigma, a, b) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _mode(mu, sigma, a, b):
    """mu clamped into [a, b]."""
    return min(max(mu, a), b)


def _prob(op, x, mu, sigma, a, b):
    if op == "=":
        return 0.0
    if op in ("<=", "≤", "<"):
        return _cdf(x, mu, sigma, a, b)
    return 1.0 - _cdf(x, mu, sigma, a, b)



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
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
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
            "a truncated normal sigma must be "
            "positive")]
    if a >= b:
        return [_issue(
            "invalid_configuration", claim,
            f"bounds [{_fmt(a)}, {_fmt(b)}] are "
            "impossible: a truncated normal lower "
            "bound must be below its upper bound")]
    mean = _mean(mu, sigma, a, b)
    variance = _variance(mu, sigma, a, b)
    sd = math.sqrt(max(variance, 0.0))
    median = _median(mu, sigma, a, b)
    mode = _mode(mu, sigma, a, b)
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
            "a truncated normal CDF is "
            "(Phi((x-mu)/sigma) - Phi(alpha)) / Z "
            "with Z = Phi(beta) - Phi(alpha), "
            f"clipped to the bounds, here {params}",
            [(_density(x, mu, sigma, a, b)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- truncated normal is "
              "continuous, so P(X = x) = 0 however "
              "tall the density is"),
             (_Phi((x - mu) / sigma)
              if op in ("<=", "≤", "<") and a < x < b
              else None,
              "Phi((x-mu)/sigma) quoted -- that "
              "is the untruncated CDF; truncation "
              "subtracts Phi(alpha) and divides "
              "by Z, the mass kept inside "
              "the bounds"),
             (1.0 - _Phi((x - mu) / sigma)
              if op in (">=", "≥", ">") and a < x < b
              else None,
              "the untruncated normal upper tail "
              "quoted -- the truncated tail is "
              "renormalised by Z and stops at "
              "the upper bound"),
             (0.0 if expected > 0 else None,
              "0 quoted -- inside the bounds "
              "every x carries some truncated "
              "normal mass below it, so this "
              "event has positive probability"),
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
                "a truncated normal mean is "
                "mu + sigma*(phi(alpha) - "
                f"phi(beta))/Z, here {params}",
                [(mu if a <= mu <= b else None,
                  "mu quoted as the mean -- that is "
                  "the untruncated normal mean; "
                  "discarding the mass outside "
                  "the bounds shifts the mean "
                  "towards the kept side"),
                 ((a + b) / 2.0,
                  "the midpoint of the bounds "
                  "quoted as the mean -- that is "
                  "the uniform mean, not the "
                  "truncated normal mean"),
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
                "a truncated normal variance is "
                "sigma^2*(1 + (alpha*phi(alpha) - "
                "beta*phi(beta))/Z - ((phi(alpha) "
                f"- phi(beta))/Z)^2), here {params}",
                [(sigma * sigma,
                  "sigma^2 quoted as the variance -- "
                  "that is the untruncated normal "
                  "variance; truncation cuts the "
                  "tails and shrinks the spread"),
                 ((b - a) ** 2 / 12.0,
                  "(b-a)^2/12 quoted -- that is "
                  "the uniform variance on the "
                  "bounds, not the truncated "
                  "normal variance"),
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
                "a truncated normal sd is the "
                "square root of its renormalised "
                f"variance, here {params}",
                [(sigma,
                  "sigma quoted as the sd -- that "
                  "is the untruncated normal sd; "
                  "truncation shrinks the spread"),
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
                "a truncated normal median solves "
                "(Phi((x-mu)/sigma) - Phi(alpha)) "
                f"/ Z = 0.5, here {params}",
                [(mu if a <= mu <= b else None,
                  "mu quoted as the median -- that "
                  "is the untruncated normal "
                  "median; renormalising moves "
                  "half the kept mass above a "
                  "different point"),
                 (mean,
                  "the mean quoted as the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        if _num(raw) < a or _num(raw) > b:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(_num(raw))} is "
                "impossible: it must lie inside "
                f"the bounds [{_fmt(a)}, {_fmt(b)}]"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, mode, claim, approx,
                "a truncated normal mode is mu "
                "clamped into the bounds "
                f"[{_fmt(a)}, {_fmt(b)}], here {params}",
                [((a + b) / 2.0,
                  "the midpoint of the bounds "
                  "quoted as the mode -- the "
                  "density peaks at mu, or at the "
                  "nearest bound when mu lies "
                  "outside"),
                 (mean,
                  "the mean quoted as the mode"),
                 (median,
                  "the median quoted as the mode")])
    return results


def extract_truncated_normal(content: str) -> list[dict]:
    """Stated truncated normal claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_truncated_normal(step.content)
        results.append({
            "step": step,
            "truncated_normal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def truncated_normal(traces, *,
                  agent_name: str | None = None,
                  tag: str | None = None,
                  limit: int = 10) -> dict:
    """Audit output steps for wrong truncated normal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in TRUNCATED_NORMAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "truncated_normal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["truncated_normal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["truncated_normal_claims_checked"] += checked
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
                "truncated_normal_claims_checked": checked,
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
        checked = agent["truncated_normal_claims_checked"]
        by_agent.append({
            **agent, "truncated_normal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["truncated_normal_error_rate"] is None,
        -(a["truncated_normal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_truncated_normal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_truncated_normal_claims": steps_with_claims,
        "truncated_normal_claims_checked": claims_checked,
        "truncated_normal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "truncated_normal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated truncated normal tail/point-"
            "probability, mean, variance, "
            "standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from mu and sigma "
            "stated with them -- a folded "
            "normal is X = |N(mu, sigma^2)|, "
            "so mu = 1, sigma = 2 has mean "
            "1.7912, variance 1.7917, median "
            "1.5245, mode 0 and P(X <= 2) = "
            "0.6247, not the unfolded mu = 1, "
            "sigma^2 = 4 or Phi(0.5) = 0.6915 "
            "however grounded. Conditional "
            "sentences are not parsed. The "
            "judge checks that numbers appear "
            "in evidence, never recomputes "
            "Phi((x-mu)/sigma) - "
            "Phi((-x-mu)/sigma), so wrong "
            "truncated normal maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on "
            "a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero "
            "-- when none was stated."),
    }
