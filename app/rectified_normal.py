"""Rectified normal audit: Y = max(0, X).

Rectification (the ReLU of a Gaussian)
clamps every negative draw to exactly 0,
so Y has an atom P(Y = 0) = Phi(-mu/sigma)
and the plain normal density above 0.
Mean mu*Phi(mu/sigma) + sigma*phi(mu/sigma);
E[Y^2] = (mu^2+sigma^2)*Phi(mu/sigma)
+ mu*sigma*phi(mu/sigma), variance
E[Y^2] - mean^2. CDF for x >= 0 is just
Phi((x-mu)/sigma) -- no renormalising.
Median is max(mu, 0): when mu <= 0 more
than half the mass sits at 0. mu = 1,
sigma = 2: P(Y = 0) = 0.3085, mean 1.3956
(not the unrectified mu = 1, not the
folded mean 1.7912, not the half-normal
mean 1.5958 which is only right at mu = 0),
variance 2.2138 (not sigma^2 = 4), sd
1.4879, median 1, P(Y <= 2) = 0.6915.
Positive points have P(Y = x) = 0; only 0
carries point mass. Sentence must say
rectified normal/Gaussian distribution/
variable/distributed and state mu and
sigma; bare RectifiedNormal(1, 2), plain
normal, folded/censored/truncated normal
and conditional not parsed; mode claims
not checked (mixed atom/density).
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

RECTIFIED_NORMAL_KINDS = (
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
    r"\brectified[-\s]*(?:normal|gaussian)(?:ly)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_MU_RE = re.compile(
    rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_SIGMA_RE = re.compile(
    rf"(?:\bsigma\b|σ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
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


def _mean(mu, sigma):
    a = mu / sigma
    return mu * _Phi(a) + sigma * _phi(a)


def _second_moment(mu, sigma):
    a = mu / sigma
    return ((mu * mu + sigma * sigma) * _Phi(a)
            + mu * sigma * _phi(a))


def _variance(mu, sigma):
    mean = _mean(mu, sigma)
    return _second_moment(mu, sigma) - mean * mean


def _folded_mean(mu, sigma):
    return (sigma * math.sqrt(2.0 / math.pi)
            * math.exp(-mu * mu / (2.0 * sigma * sigma))
            + mu * (1.0 - 2.0 * _Phi(-mu / sigma)))


def _folded_variance(mu, sigma):
    mean = _folded_mean(mu, sigma)
    return mu * mu + sigma * sigma - mean * mean


def _cdf(x, mu, sigma):
    """P(Y <= x): atom at 0, plain Phi above."""
    if x < 0:
        return 0.0
    return _Phi((x - mu) / sigma)


def _density(x, mu, sigma):
    if x <= 0:
        return 0.0
    return _phi((x - mu) / sigma) / sigma


def _median(mu, sigma):
    """max(mu, 0): mu <= 0 puts most mass at 0."""
    return max(mu, 0.0)


def _prob(op, x, mu, sigma):
    if op == "=":
        if x == 0:
            return _Phi(-mu / sigma)
        return 0.0
    if op in ("<=", "\u2264"):
        return _cdf(x, mu, sigma)
    if op == "<":
        if x <= 0:
            return 0.0
        return _Phi((x - mu) / sigma)
    if op in (">=", "\u2265"):
        if x <= 0:
            return 1.0
        return 1.0 - _Phi((x - mu) / sigma)
    # op == ">"
    if x < 0:
        return 1.0
    return 1.0 - _Phi((x - mu) / sigma)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _MU_RE.search(sentence)
    sigma_match = _SIGMA_RE.search(sentence)
    if mu_match is None or sigma_match is None:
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
    if sigma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"sigma = {_fmt(sigma)} is impossible: "
            "a rectified normal sigma must be "
            "positive")]
    mean = _mean(mu, sigma)
    variance = _variance(mu, sigma)
    sd = math.sqrt(max(variance, 0.0))
    median = _median(mu, sigma)
    params = f"mu = {_fmt(mu)}, sigma = {_fmt(sigma)}"

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, mu, sigma)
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
            "rectifying Y = max(0, X) piles all "
            "the negative mass onto exactly 0, so "
            "P(Y = 0) = Phi(-mu/sigma) and the CDF "
            "above 0 is the plain Phi((x-mu)/sigma), "
            f"here {params}",
            [(_density(x, mu, sigma)
              if op == "=" and x > 0 else None,
              "the density quoted as a point "
              "probability -- positive points of "
              "a rectified normal carry no point "
              "mass, only 0 does"),
             (0.0 if op == "=" and x == 0 else None,
              "0 quoted as if continuous -- 0 "
              "carries an atom: every negative "
              "draw is clamped to exactly 0"),
             (((_Phi((x - mu) / sigma)
                - _Phi(-mu / sigma))
               / (1.0 - _Phi(-mu / sigma)))
              if op in ("<=", "\u2264", "<") and x > 0
              else None,
              "the truncated-normal CDF quoted "
              "-- truncation discards and "
              "renormalises; rectification keeps "
              "the mass at 0, so the CDF stays "
              "Phi((x-mu)/sigma)"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(_num(raw))} is "
                "impossible: a rectified normal "
                "is never negative, so its mean "
                "cannot be either"))
        else:
            _check(
                results, "wrong_mean", "the mean",
                raw, mean, claim, approx,
                "a rectified normal mean is "
                "mu*Phi(mu/sigma) + "
                f"sigma*phi(mu/sigma), here {params}",
                [(mu if mu >= 0 else None,
                  "mu quoted as the mean -- that is "
                  "the unrectified normal mean; "
                  "clamping negatives to 0 raises "
                  "the mean"),
                 (_folded_mean(mu, sigma),
                  "the folded normal mean quoted "
                  "-- folding |X| flips negatives "
                  "up, rectification clamps them "
                  "to 0, so the folded mean is "
                  "higher"),
                 (sigma * math.sqrt(2.0 / math.pi)
                  if mu != 0 else None,
                  "sigma*sqrt(2/pi) quoted -- that "
                  "is the half-normal mean, only "
                  "right when mu = 0"),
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
                "a rectified normal variance is "
                "E[Y^2] - mean^2 with E[Y^2] = "
                "(mu^2+sigma^2)*Phi(mu/sigma) + "
                f"mu*sigma*phi(mu/sigma), here {params}",
                [(sigma * sigma,
                  "sigma^2 quoted as the variance -- "
                  "that is the unrectified normal "
                  "variance; clamping negatives "
                  "to 0 shrinks the spread"),
                 (_second_moment(mu, sigma),
                  "E[Y^2] quoted as the variance -- "
                  "subtract mean^2"),
                 (_folded_variance(mu, sigma),
                  "the folded normal variance "
                  "quoted -- folding flips "
                  "negatives up instead of "
                  "clamping them to 0"),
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
                "a rectified normal sd is the "
                "square root of its clamped "
                f"variance, here {params}",
                [(sigma,
                  "sigma quoted as the sd -- that "
                  "is the unrectified normal sd; "
                  "clamping shrinks the spread"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                "impossible: a rectified normal "
                "is never negative"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a rectified normal median is "
                "max(mu, 0) -- when mu <= 0 more "
                f"than half the mass sits at 0, here {params}",
                [(mu if mu < 0 else None,
                  "mu quoted as the median -- mu "
                  "is negative, but a rectified "
                  "normal is never negative and "
                  "most of its mass is at 0"),
                 (mean,
                  "the mean quoted as the median")])
    return results


def extract_rectified_normal(content: str) -> list[dict]:
    """Stated rectified normal claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_rectified_normal(step.content)
        results.append({
            "step": step,
            "rectified_normal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def rectified_normal(traces, *,
                  agent_name: str | None = None,
                  tag: str | None = None,
                  limit: int = 10) -> dict:
    """Audit output steps for wrong rectified normal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in RECTIFIED_NORMAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "rectified_normal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["rectified_normal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["rectified_normal_claims_checked"] += checked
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
                "rectified_normal_claims_checked": checked,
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
        checked = agent["rectified_normal_claims_checked"]
        by_agent.append({
            **agent, "rectified_normal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["rectified_normal_error_rate"] is None,
        -(a["rectified_normal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_rectified_normal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_rectified_normal_claims": steps_with_claims,
        "rectified_normal_claims_checked": claims_checked,
        "rectified_normal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "rectified_normal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated rectified normal probability, "
            "mean, variance, standard-deviation "
            "and median claims in output steps "
            "are recomputed from mu and sigma "
            "stated with them -- rectifying "
            "Y = max(0, X) piles the negative "
            "mass onto exactly 0, so mu = 1, "
            "sigma = 2 has P(Y = 0) = 0.3085, "
            "mean 1.3956, variance 2.2138, "
            "median 1 and P(Y <= 2) = 0.6915, "
            "not the unrectified mu = 1, "
            "sigma^2 = 4, the folded mean "
            "1.7912 or a zero point mass at "
            "0 however grounded. Conditional "
            "sentences are not parsed. The "
            "judge checks that numbers appear "
            "in evidence, never recomputes "
            "Phi(-mu/sigma), so wrong "
            "rectified normal maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on "
            "a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero "
            "-- when none was stated."),
    }
