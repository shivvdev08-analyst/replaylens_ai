"""Generalized Pareto audit: xi sets the tail.

A generalized Pareto (GPD) variable has shape
xi and scale sigma > 0, location 0, support
x >= 0 (and x <= -sigma/xi when xi < 0), CDF
1 - (1 + xi*x/sigma)^(-1/xi) and density
(1/sigma)(1 + xi*x/sigma)^(-1/xi-1); xi = 0 is
the exponential limit 1 - exp(-x/sigma). The
heavy right tail for xi > 0 means moments
exist only for small enough xi: mean
sigma/(1-xi) only if xi < 1, variance
sigma^2/((1-xi)^2*(1-2xi)) only if xi < 1/2,
skewness 2(1+xi)*sqrt(1-2xi)/(1-3xi) only if
xi < 1/3 -- a finite mean/variance/sd/skewness
claim at or above those thresholds is
impossible, however grounded. Median
(sigma/xi)(2^xi - 1) (sigma*ln2 at xi = 0) and
mode 0 (the upper endpoint -sigma/xi when
xi < -1, where the density blows up) always
exist. xi = 0.25, sigma = 2: mean 2.6667 (not
sigma = 2, the exponential mean), variance
14.2222 (not sigma^2 = 4), sd 3.7712, median
1.5137 (not sigma*ln2 = 1.3863), mode 0,
skewness 7.0711 (not 2, the exponential
skewness), P(X <= 2) = 0.5904, density at 2
is 0.16384. Sentence must say generalized /
generalised Pareto distribution/variable/
distributed and state xi and sigma; bare
GeneralizedPareto(0.25, 2), plain Pareto and
conditional not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

GENERALIZED_PARETO_KINDS = (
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
    r"\bgenerali[sz]ed[-\s]+pareto(?:ly)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_XI_RES = (
    re.compile(
        rf"shape\s*(?:xi|ξ)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bxi\b|ξ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_SIGMA_RES = (
    re.compile(
        rf"scale\s*(?:sigma|σ)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bsigma\b|σ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)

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


def _param(sentence, patterns):
    for pattern in patterns:
        match = pattern.search(sentence)
        if match is not None:
            return match
    return None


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


def _upper(xi, sigma):
    """Finite upper endpoint when xi < 0, else None."""
    return -sigma / xi if xi < 0 else None


def _cdf(x, xi, sigma):
    if x <= 0:
        return 0.0
    upper = _upper(xi, sigma)
    if upper is not None and x >= upper:
        return 1.0
    if xi == 0:
        return 1.0 - math.exp(-x / sigma)
    return 1.0 - (1.0 + xi * x / sigma) ** (-1.0 / xi)


def _density(x, xi, sigma):
    if x < 0:
        return 0.0
    upper = _upper(xi, sigma)
    if upper is not None and x > upper:
        return 0.0
    if xi == 0:
        return math.exp(-x / sigma) / sigma
    base = 1.0 + xi * x / sigma
    if base <= 0:
        # Exactly at the upper endpoint: the
        # density is 0 for -1 < xi < 0, 1/sigma
        # at xi = -1 and unbounded for xi < -1.
        if xi < -1:
            return math.inf
        return 1.0 / sigma if xi == -1 else 0.0
    return (1.0 / sigma) * base ** (-1.0 / xi - 1.0)


def _prob(op, x, xi, sigma):
    if op == "=":
        return 0.0
    cdf = _cdf(x, xi, sigma)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    xi_match = _param(sentence, _XI_RES)
    sigma_match = _param(sentence, _SIGMA_RES)
    if xi_match is None or sigma_match is None:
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
    xi = _num(xi_match.group("value"))
    sigma = _num(sigma_match.group("value"))
    if sigma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"sigma = {_fmt(sigma)} is impossible: "
            "a generalized Pareto scale sigma "
            "must be positive (the shape xi may "
            "be negative, zero or positive)")]
    # Moments exist only below xi thresholds;
    # median and mode always exist.
    mean = sigma / (1.0 - xi) if xi < 1 else None
    variance = (sigma * sigma
                / ((1.0 - xi) ** 2 * (1.0 - 2.0 * xi))
                if xi < 0.5 else None)
    sd = math.sqrt(variance) if variance is not None else None
    median = (sigma * math.log(2.0) if xi == 0
              else (sigma / xi) * (2.0 ** xi - 1.0))
    mode = 0.0 if xi >= -1 else -sigma / xi
    skewness = (2.0 * (1.0 + xi)
                * math.sqrt(1.0 - 2.0 * xi)
                / (1.0 - 3.0 * xi)
                if xi < 1.0 / 3.0 else None)
    params = (f"xi = {_fmt(xi)}, "
              f"sigma = {_fmt(sigma)}")

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, xi, sigma)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        # Plain-Pareto trap: a Type I Pareto with
        # minimum sigma and shape 1/xi has CDF
        # 1 - (sigma/x)^(1/xi) -- quoting it
        # forgets the GPD starts at 0 with CDF
        # 1 - (1 + xi*x/sigma)^(-1/xi). The
        # exponential CDF is the xi = 0 case only.
        plain_pareto = None
        if xi > 0 and x >= sigma:
            plain_pareto = 1.0 - (sigma / x) ** (1.0 / xi)
        elif xi > 0 and x > 0:
            plain_pareto = 0.0
        exponential_cdf = (1.0 - math.exp(-x / sigma)
                           if x > 0 else None)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a generalized Pareto CDF is "
            "1 - (1 + xi*x/sigma)^(-1/xi) for "
            "x >= 0 (1 - exp(-x/sigma) at xi = 0; "
            "1 beyond the upper endpoint "
            "-sigma/xi when xi < 0), here "
            f"{params}",
            [(_density(x, xi, sigma)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a generalized "
              "Pareto is continuous, so "
              "P(X = x) = 0 at every point"),
             (plain_pareto if op in ("<=", "≤", "<")
              else None,
              "the plain Pareto CDF "
              "1 - (sigma/x)^(1/xi) quoted -- "
              "a generalized Pareto starts at "
              "0, so P(X <= x) = "
              "1 - (1 + xi*x/sigma)^(-1/xi)"),
             (exponential_cdf
              if op in ("<=", "≤", "<") else None,
              "the exponential CDF "
              "1 - exp(-x/sigma) quoted -- that "
              "is only the xi = 0 case"),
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
                "is impossible: a generalized "
                "Pareto mean sigma/(1-xi) exists "
                f"only for xi < 1, here {params} -- "
                "the right tail is too heavy, so "
                "the mean does not exist (the mode "
                "and median still do)"))
        else:
            _check(
                results, "wrong_mean", "the mean",
                raw, mean, claim, approx,
                "a generalized Pareto mean is "
                "sigma/(1-xi) (xi < 1), "
                f"here {params}",
                [(sigma,
                  "sigma quoted as the mean -- "
                  "sigma is the exponential "
                  "(xi = 0) mean; the generalized "
                  "Pareto mean is sigma/(1-xi)"),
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
                "a generalized Pareto variance "
                "sigma^2/((1-xi)^2*(1-2xi)) "
                "exists only for xi < 1/2, here "
                f"{params} -- the right tail is "
                "too heavy, so the variance does "
                "not exist"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "a generalized Pareto variance is "
                "sigma^2/((1-xi)^2*(1-2xi)) "
                f"(xi < 1/2), here {params}",
                [(sigma * sigma,
                  "sigma^2 quoted as the "
                  "variance -- sigma^2 is the "
                  "exponential (xi = 0) variance; "
                  "the true variance is "
                  "sigma^2/((1-xi)^2*(1-2xi))"),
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
                "a generalized Pareto sd exists "
                "only for xi < 1/2 (it is the "
                "square root of "
                "sigma^2/((1-xi)^2*(1-2xi))), "
                f"here {params} -- the right tail "
                "is too heavy, so the sd does "
                "not exist"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation",
                raw, sd, claim, approx,
                "a generalized Pareto sd is "
                "sigma/((1-xi)*sqrt(1-2xi)) "
                f"(xi < 1/2), here {params}",
                [(sigma,
                  "sigma quoted as the sd -- "
                  "sigma is the exponential "
                  "(xi = 0) sd; the true sd is "
                  "sigma/((1-xi)*sqrt(1-2xi))"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, median, claim, approx,
            "a generalized Pareto median is "
            "(sigma/xi)(2^xi - 1) (sigma*ln2 at "
            f"xi = 0), here {params}",
            [(sigma * math.log(2.0),
              "sigma*ln2 quoted as the median "
              "-- that is the exponential "
              "(xi = 0) median; the generalized "
              "Pareto median is "
              "(sigma/xi)(2^xi - 1)"),
             (mean if mean is not None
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
            "a generalized Pareto mode is 0 for "
            "xi >= -1 (the upper endpoint "
            "-sigma/xi for xi < -1, where the "
            f"density blows up), here {params}",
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
                "a generalized Pareto skewness "
                "2(1+xi)*sqrt(1-2xi)/(1-3xi) "
                "exists only for xi < 1/3, here "
                f"{params} -- the right tail is "
                "too heavy, so the skewness does "
                "not exist"))
        else:
            _check(
                results, "wrong_skewness", "the skewness",
                raw, skewness, claim, approx,
                "a generalized Pareto skewness is "
                "2(1+xi)*sqrt(1-2xi)/(1-3xi) "
                f"(xi < 1/3), here {params}",
                [(2.0,
                  "2 quoted as the skewness -- "
                  "2 is the exponential (xi = 0) "
                  "skewness; the generalized "
                  "Pareto skewness is "
                  "2(1+xi)*sqrt(1-2xi)/(1-3xi)"),
                 (0.0,
                  "zero skewness quoted -- a "
                  "generalized Pareto with "
                  "xi < 1/3 is not symmetric "
                  "unless xi = -1")])
    return results


def extract_generalized_pareto(content: str) -> list[dict]:
    """Stated generalized Pareto claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_generalized_pareto(step.content)
        results.append({
            "step": step,
            "generalized_pareto_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def generalized_pareto(traces, *,
                       agent_name: str | None = None,
                       tag: str | None = None,
                       limit: int = 10) -> dict:
    """Audit output steps for wrong generalized Pareto maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in GENERALIZED_PARETO_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "generalized_pareto_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["generalized_pareto_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["generalized_pareto_claims_checked"] += checked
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
                "generalized_pareto_claims_checked": checked,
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
        checked = agent["generalized_pareto_claims_checked"]
        by_agent.append({
            **agent, "generalized_pareto_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["generalized_pareto_error_rate"] is None,
        -(a["generalized_pareto_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_generalized_pareto_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_generalized_pareto_claims": steps_with_claims,
        "generalized_pareto_claims_checked": claims_checked,
        "generalized_pareto_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "generalized_pareto_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated generalized Pareto probability, "
            "mean, variance, standard-deviation, "
            "median, mode and skewness claims in "
            "output steps are recomputed from xi "
            "and sigma stated with them -- moments "
            "exist only for small enough xi, so "
            "xi = 0.25, sigma = 2 has mean 2.6667, "
            "median 1.5137, mode 0, variance "
            "14.2222, sd 3.7712, skewness 7.0711, "
            "P(X <= 2) = 0.5904 and P(X > 2) = "
            "0.4096, not sigma = 2 as the mean or "
            "sd, sigma^2 = 4 as the variance, "
            "sigma*ln2 = 1.3863 as the median, 2 "
            "as the skewness, the plain Pareto or "
            "exponential CDF or a finite mean at "
            "xi >= 1, variance/sd at xi >= 1/2 or "
            "skewness at xi >= 1/3 however "
            "grounded. Conditional sentences are "
            "not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes the generalized Pareto "
            "CDF 1 - (1 + xi*x/sigma)^(-1/xi), so "
            "wrong generalized Pareto maths "
            "passes judging whenever its numbers "
            "are grounded -- judge_passed=true on "
            "a worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when "
            "none was stated."),
    }
