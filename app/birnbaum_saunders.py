"""Birnbaum-Saunders audit: beta is the median.

A Birnbaum-Saunders (fatigue-life) variable
has shape alpha and scale beta, support
x > 0, CDF Phi((sqrt(x/beta) -
sqrt(beta/x))/alpha). At x = beta the
argument is 0, so beta is exactly the
median -- but the right tail pulls the
mean above it: mean = beta*(1 + alpha^2/2),
variance = (alpha*beta)^2*(1 + 5*alpha^2/4),
skewness = 4*alpha*(11*alpha^2 + 6) /
(5*alpha^2 + 4)^1.5, and the mode sits
below beta (no elementary closed form
used here; it is located numerically on
the log-density). alpha = 0.5, beta = 2:
mean 2.25 (not beta = 2), variance 1.3125
(not (alpha*beta)^2 = 1), sd 1.1456 (not
alpha*beta = 1), median 2, mode 1.5370,
skewness 1.4548 (not alpha = 0.5),
P(X <= 2) = 0.5, P(X <= 4) = 0.9214 (not
the normal-with-mean-beta-sd-alpha*beta
0.9772). Sentence must say Birnbaum-
Saunders / fatigue-life distribution/
variable/distributed and state alpha and
beta; bare BirnbaumSaunders(0.5, 2),
plain normal/lognormal and conditional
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

BIRNBAUM_SAUNDERS_KINDS = (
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
    r"\b(?:birnbaum[-\s]*saunders|fatigue[-\s]*life)"
    r"(?:ly)?[-\s]*"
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

_PHI = NormalDist().cdf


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


def _mean(alpha, beta):
    return beta * (1.0 + alpha * alpha / 2.0)


def _variance(alpha, beta):
    return (alpha * beta) ** 2 * (1.0 + 5.0 * alpha * alpha / 4.0)


def _skewness(alpha):
    return (4.0 * alpha * (11.0 * alpha * alpha + 6.0)
            / (5.0 * alpha * alpha + 4.0) ** 1.5)


def _cdf(x, alpha, beta):
    if x <= 0:
        return 0.0
    return _PHI((math.sqrt(x / beta)
                 - math.sqrt(beta / x)) / alpha)


def _density(x, alpha, beta):
    if x <= 0:
        return 0.0
    return (1.0 / (2.0 * alpha * beta * math.sqrt(2.0 * math.pi))
            * ((beta / x) ** 1.5 + math.sqrt(beta / x))
            * math.exp(-(x / beta + beta / x - 2.0)
                       / (2.0 * alpha * alpha)))


def _mode(alpha, beta):
    # Unimodal density with mode below beta;
    # golden-section search on log x.
    def log_density(t):
        x = math.exp(t)
        return (-math.log(2.0 * alpha * beta
                          * math.sqrt(2.0 * math.pi))
                + math.log((beta / x) ** 1.5
                           + math.sqrt(beta / x))
                - (x / beta + beta / x - 2.0)
                / (2.0 * alpha * alpha))
    lo = math.log(beta) - 30.0
    hi = math.log(beta)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    for _ in range(200):
        if log_density(c) < log_density(d):
            lo = c
        else:
            hi = d
        c = hi - inv_phi * (hi - lo)
        d = lo + inv_phi * (hi - lo)
    return math.exp((lo + hi) / 2.0)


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
            "Birnbaum-Saunders shape alpha and "
            "scale beta must be positive")]
    mean = _mean(alpha, beta)
    variance = _variance(alpha, beta)
    sd = math.sqrt(max(variance, 0.0))
    mode = _mode(alpha, beta)
    skewness = _skewness(alpha)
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
        # Normal trap: N(beta, alpha*beta) CDF --
        # beta is the median and alpha*beta only
        # a rough spread, so this is wrong away
        # from x = beta.
        normal = _PHI((x - beta) / (alpha * beta))
        if op in (">=", "≥", ">"):
            normal = 1.0 - normal
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a Birnbaum-Saunders CDF is "
            "Phi((sqrt(x/beta) - sqrt(beta/x))/alpha) "
            f"for x > 0 (0 at or below 0), here {params}",
            [(_density(x, alpha, beta)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a Birnbaum-Saunders "
              "is continuous, so P(X = x) = 0 at "
              "every point"),
             (normal if op != "=" and x != beta else None,
              "the normal CDF with mean beta and "
              "sd alpha*beta quoted -- beta is "
              "the median, not the mean, and the "
              "fatigue-life CDF is "
              "Phi((sqrt(x/beta) - sqrt(beta/x))"
              "/alpha)"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        _check(
            results, "wrong_mean", "the mean",
            raw, mean, claim, approx,
            "a Birnbaum-Saunders mean is "
            "beta*(1 + alpha^2/2) -- beta is the "
            f"median, not the mean, here {params}",
            [(beta,
              "beta quoted as the mean -- beta "
              "is the median; the right tail "
              "pulls the mean to "
              "beta*(1 + alpha^2/2)"),
             (alpha if alpha != mean else None,
              "alpha quoted as the mean -- alpha "
              "is the shape, not a centre"),
             (mode if mode != mean else None,
              "the mode quoted as the mean"),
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
                "a Birnbaum-Saunders variance is "
                "(alpha*beta)^2*(1 + 5*alpha^2/4), "
                f"here {params}",
                [((alpha * beta) ** 2,
                  "(alpha*beta)^2 quoted as the "
                  "variance -- the true variance "
                  "carries the extra factor "
                  "(1 + 5*alpha^2/4)"),
                 (beta * beta if beta * beta != variance
                  else None,
                  "beta^2 quoted as the variance -- "
                  "beta is the median/scale, not a "
                  "spread"),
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
                "a Birnbaum-Saunders sd is "
                "alpha*beta*sqrt(1 + 5*alpha^2/4), "
                f"here {params}",
                [(alpha * beta,
                  "alpha*beta quoted as the sd -- "
                  "the true sd carries the extra "
                  "factor sqrt(1 + 5*alpha^2/4)"),
                 (alpha if alpha != sd else None,
                  "alpha quoted as the sd -- alpha "
                  "is the shape, not a spread"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, beta, claim, approx,
            "a Birnbaum-Saunders median is beta "
            "exactly (the CDF argument "
            f"sqrt(x/beta) - sqrt(beta/x) is 0 at "
            f"x = beta), here {params}",
            [(mean if mean != beta else None,
              "the mean quoted as the median -- "
              "the median is beta, the mean sits "
              "above it"),
             (mode if mode != beta else None,
              "the mode quoted as the median"),
             (alpha if alpha != beta else None,
              "alpha quoted as the median -- "
              "alpha is the shape, the median "
              "is beta")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mode, claim, approx,
            "a Birnbaum-Saunders mode sits below "
            "beta (located numerically on the "
            f"log-density), here {params}",
            [(beta,
              "beta quoted as the mode -- beta "
              "is the median; the density peaks "
              "below it"),
             (mean if mean != mode else None,
              "the mean quoted as the mode"),
             (alpha if alpha != mode else None,
              "alpha quoted as the mode -- alpha "
              "is the shape, not a centre")])
    if skewness_match is not None:
        raw = skewness_match.group("value")
        _check(
            results, "wrong_skewness", "the skewness",
            raw, skewness, claim, approx,
            "a Birnbaum-Saunders skewness is "
            "4*alpha*(11*alpha^2 + 6)/"
            f"(5*alpha^2 + 4)^1.5, here {params}",
            [(alpha if alpha != skewness else None,
              "alpha quoted as the skewness -- "
              "alpha is the shape; skewness is "
              "4*alpha*(11*alpha^2 + 6)/"
              "(5*alpha^2 + 4)^1.5"),
             (0.0,
              "zero skewness quoted -- a "
              "Birnbaum-Saunders is right-skewed "
              "for every alpha > 0")])
    return results


def extract_birnbaum_saunders(content: str) -> list[dict]:
    """Stated Birnbaum-Saunders claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_birnbaum_saunders(step.content)
        results.append({
            "step": step,
            "birnbaum_saunders_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def birnbaum_saunders(traces, *,
                       agent_name: str | None = None,
                       tag: str | None = None,
                       limit: int = 10) -> dict:
    """Audit output steps for wrong Birnbaum-Saunders maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in BIRNBAUM_SAUNDERS_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "birnbaum_saunders_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["birnbaum_saunders_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["birnbaum_saunders_claims_checked"] += checked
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
                "birnbaum_saunders_claims_checked": checked,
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
        checked = agent["birnbaum_saunders_claims_checked"]
        by_agent.append({
            **agent, "birnbaum_saunders_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["birnbaum_saunders_error_rate"] is None,
        -(a["birnbaum_saunders_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_birnbaum_saunders_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_birnbaum_saunders_claims": steps_with_claims,
        "birnbaum_saunders_claims_checked": claims_checked,
        "birnbaum_saunders_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "birnbaum_saunders_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Birnbaum-Saunders probability, "
            "mean, variance, standard-deviation, "
            "median, mode and skewness claims in "
            "output steps are recomputed from alpha "
            "and beta stated with them -- beta is "
            "the median, not the mean, so "
            "alpha = 0.5, beta = 2 has mean 2.25, "
            "median 2, mode 1.5370, variance "
            "1.3125, sd 1.1456, skewness 1.4548, "
            "P(X <= 2) = 0.5 and P(X <= 4) = "
            "0.9214, not beta as the mean or mode, "
            "(alpha*beta)^2 = 1 as the variance, "
            "alpha*beta = 1 as the sd, alpha as "
            "the skewness or the normal CDF with "
            "mean beta however grounded. "
            "Conditional sentences are not parsed. "
            "The judge checks that numbers appear "
            "in evidence, never recomputes the "
            "fatigue-life CDF, so wrong "
            "Birnbaum-Saunders maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on a "
            "worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when none "
            "was stated."),
    }
