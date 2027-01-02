"""Moyal audit: right-skewed, mode at mu.

Parameterization used here, stated explicitly
because sources differ: location mu (any real),
scale sigma > 0, support all reals, density
f(x) = exp(-(z + exp(-z))/2) / (sqrt(2 pi) sigma)
with z = (x - mu)/sigma, CDF
F(x) = erfc(exp(-z/2)/sqrt(2)). Centre measures
split apart: mode = mu (density peaks there),
median = mu + 0.7876 sigma, mean = mu +
sigma*(gamma + ln 2) = mu + 1.2704 sigma
(gamma = 0.5772, Euler-Mascheroni), variance
= pi^2 sigma^2/2 = 4.9348 sigma^2, sd =
pi sigma/sqrt(2) = 2.2214 sigma, skewness
1.5351 (a constant, independent of mu and
sigma). mu = 0, sigma = 1: mean 1.2704 (not
the normal mean/mode 0, not the Gumbel mean
0.5772), variance 4.9348 (not sigma^2, not
the Gumbel variance 1.6449), sd 2.2214,
median 0.7876 (not 0, not the Gumbel median
0.3665), mode 0, skewness 1.5351 (not the
normal 0, not the Gumbel 1.1395),
P(X <= 0) = 0.3173 (not 0.5), P(X <= 1) =
0.5442 (not the Gumbel CDF 0.6922, not the
normal CDF 0.8413), P(X > 1) = 0.4558,
density at 0 is 0.2420. All moments are
finite. Sentence must say Moyal
distribution/distributed/variable and state
both location mu and scale sigma; bare
Moyal(0, 1), Gumbel and conditional
sentences are not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

MOYAL_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_sd",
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
    r"\bmoyal[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_MU_RES = (
    re.compile(
        rf"\blocation\s+(?:parameter\s+)?(?:mu|μ)\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"\blocation\s+parameter\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_SIGMA_RES = (
    re.compile(
        rf"\bscale\s+(?:parameter\s+)?(?:sigma|σ)\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"(?:\bsigma\b|σ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"\bscale\s+parameter\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)

_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*\+?"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_INFINITE = (
    r"(?:infinite|infinity|undefined|"
    r"does\s+not\s+exist|doesn't\s+exist|"
    r"not\s+finite|no\s+finite\s+\w+)")
_MEAN_RE = re.compile(
    r"\bmean\s*(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_VARIANCE_RE = re.compile(
    r"\bvariance\s*(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_SD_RE = re.compile(
    r"(?:standard\s+deviation|(?-i:\bSD\b))\s*"
    r"(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_SKEWNESS_RE = re.compile(
    r"\bskewness\s*(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_MEDIAN_RE = re.compile(
    r"\bmedian\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_MODE_RE = re.compile(
    r"\bmode\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)

# Euler-Mascheroni constant; the mean sits
# gamma + ln 2 scales above mu.
_GAMMA = 0.5772156649015329
_MEAN_FACTOR = _GAMMA + math.log(2.0)  # 1.2703628455
# Median offset: erfc(exp(-z/2)/sqrt(2)) = 1/2
# has no elementary closed form; verified by
# numerical integration / bisection.
_MEDIAN_FACTOR = 0.7875975992017821
_SKEWNESS = 1.5351415907229062
# Gumbel values with the same location/scale,
# the neighbouring distribution quoted instead.
_GUMBEL_MEDIAN_FACTOR = 0.3665129205816644
_GUMBEL_SKEWNESS = 1.1395470994046486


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


def _cdf(x, mu, sigma):
    z = (x - mu) / sigma
    if z < -1400.0:
        return 0.0
    return math.erfc(math.exp(-z / 2.0) / math.sqrt(2.0))


def _density(x, mu, sigma):
    z = (x - mu) / sigma
    if z < -700.0:
        return 0.0
    return (math.exp(-0.5 * (z + math.exp(-z)))
            / (math.sqrt(2.0 * math.pi) * sigma))


def _prob(op, x, mu, sigma):
    if op == "=":
        return 0.0
    cdf = _cdf(x, mu, sigma)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _param(sentence, _MU_RES)
    sigma_match = _param(sentence, _SIGMA_RES)
    if mu_match is None or sigma_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    skewness_match = _SKEWNESS_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and skewness_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    mu = _num(mu_match.group("value"))
    sigma = _num(sigma_match.group("value"))
    if sigma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"location mu = {_fmt(mu)} and "
            f"scale sigma = {_fmt(sigma)} are "
            "impossible together: a Moyal needs "
            "scale sigma > 0")]
    params = (f"location mu = {_fmt(mu)}, "
              f"scale sigma = {_fmt(sigma)}")
    mean = mu + sigma * _MEAN_FACTOR
    variance = sigma ** 2 * math.pi ** 2 / 2.0
    sd = sigma * math.pi / math.sqrt(2.0)
    median = mu + sigma * _MEDIAN_FACTOR
    mode = mu
    skewness = _SKEWNESS
    # Gumbel values with the same mu/sigma and
    # normal values (mean/median mu, sd sigma).
    gumbel_mean = mu + sigma * _GAMMA
    gumbel_variance = sigma ** 2 * math.pi ** 2 / 6.0
    gumbel_sd = sigma * math.pi / math.sqrt(6.0)
    gumbel_median = mu + sigma * _GUMBEL_MEDIAN_FACTOR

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
        z = (x - mu) / sigma
        gumbel_cdf = (math.exp(-math.exp(-z))
                      if z > -700.0 else 0.0)
        normal_cdf = 0.5 * (1.0 + math.erf(
            z / math.sqrt(2.0)))
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a Moyal CDF is "
            "erfc(exp(-z/2)/sqrt(2)) with "
            f"z = (x - mu)/sigma, here {params}",
            [(_density(x, mu, sigma)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a Moyal variable "
              "is continuous, so P(X = x) = 0 at "
              "every point"),
             (gumbel_cdf
              if op in ("<=", "≤", "<") else None,
              "the Gumbel CDF exp(-exp(-z)) "
              "quoted -- the Moyal CDF is "
              "erfc(exp(-z/2)/sqrt(2))"),
             (1.0 - gumbel_cdf
              if op in (">=", "≥", ">") else None,
              "the Gumbel survival "
              "1 - exp(-exp(-z)) quoted -- "
              "the Moyal tail is "
              "1 - erfc(exp(-z/2)/sqrt(2))"),
             (normal_cdf
              if op in ("<=", "≤", "<") else None,
              "the normal CDF Phi(z) quoted "
              "-- a Moyal variable is "
              "right-skewed, not normal; its "
              "CDF is erfc(exp(-z/2)/sqrt(2))"),
             (1.0 - normal_cdf
              if op in (">=", "≥", ">") else None,
              "the normal survival 1 - Phi(z) "
              "quoted -- a Moyal variable is "
              "right-skewed, not normal"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)

    # (match, kind, label, finite value, workings, traps)
    moment_claims = (
        (mean_match, "wrong_mean", "mean", mean,
         "a Moyal mean is mu + sigma*(gamma + "
         "ln 2), here " + params,
         [(gumbel_mean,
           "the Gumbel mean mu + gamma*sigma "
           "quoted as the mean -- the Moyal "
           "mean is mu + sigma*(gamma + ln 2), "
           "higher by sigma*ln 2"),
          (mu,
           "the location mu quoted as the "
           "mean -- that is the Moyal mode "
           "(and the normal mean); the "
           "right-skewed Moyal mean sits "
           "1.2704 sigma above mu"),
          (median,
           "the median quoted as the mean -- "
           "the right tail pulls the mean "
           "above the median")]),
        (variance_match, "wrong_variance", "variance",
         variance,
         "a Moyal variance is pi^2 sigma^2/2, "
         "here " + params,
         [(gumbel_variance,
           "the Gumbel variance "
           "pi^2 sigma^2/6 quoted as the "
           "variance -- the Moyal variance "
           "is pi^2 sigma^2/2, three times "
           "as large"),
          (sigma ** 2,
           "sigma^2 quoted as the variance "
           "-- that is the normal variance "
           "with sd sigma; the Moyal "
           "variance is pi^2 sigma^2/2"),
          (sd,
           "the standard deviation quoted as "
           "the variance -- the variance is "
           "its square")]),
        (sd_match, "wrong_sd", "standard deviation",
         sd,
         "a Moyal standard deviation is "
         "pi sigma/sqrt(2), here " + params,
         [(gumbel_sd,
           "the Gumbel standard deviation "
           "pi sigma/sqrt(6) quoted -- the "
           "Moyal sd is pi sigma/sqrt(2)"),
          (sigma,
           "the scale sigma quoted as the "
           "standard deviation -- that is "
           "the normal sd with scale sigma; "
           "the Moyal sd is pi sigma/sqrt(2)"),
          (variance,
           "the variance quoted as the "
           "standard deviation -- the sd is "
           "its square root")]),
        (skewness_match, "wrong_skewness", "skewness",
         skewness,
         "a Moyal skewness is the constant "
         "1.5351, independent of mu and "
         "sigma, here " + params,
         [(0.0,
           "0 quoted as the skewness -- that "
           "is the normal skewness "
           "(symmetric); a Moyal variable "
           "is right-skewed with skewness "
           "1.5351"),
          (_GUMBEL_SKEWNESS,
           "the Gumbel skewness quoted -- "
           "the Moyal skewness is the "
           "constant 1.5351, larger than "
           "the Gumbel 1.1395")]),
    )
    for (match, kind, label, finite,
         workings, traps) in moment_claims:
        if match is None:
            continue
        if match.group("infinite"):
            results.append(_issue(
                kind, claim,
                f"the {label} is not infinite "
                f"or undefined here: {params} "
                f"has a finite {label} equal "
                f"to {_fmt(finite)} -- every "
                "Moyal moment is finite"))
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if kind in ("wrong_variance", "wrong_sd") \
                and claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a {label} of {_fmt(claimed)} is "
                f"impossible: the {label} is "
                f"{_fmt(finite)}, never negative"))
            continue
        _check(
            results, kind, f"the {label}", raw,
            finite, claim, approx, workings, traps)

    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, median, claim, approx,
            "a Moyal median is mu + 0.7876 "
            f"sigma, here {params}",
            [(mu,
              "the location mu quoted as the "
              "median -- that is the Moyal "
              "mode (and the normal median); "
              "only 0.3173 of the Moyal mass "
              "sits at or below mu"),
             (gumbel_median,
              "the Gumbel median mu + 0.3665 "
              "sigma quoted as the median -- "
              "the Moyal median is mu + "
              "0.7876 sigma"),
             (mean,
              "the mean quoted as the median "
              "-- the right tail pulls the "
              "mean above the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mode, claim, approx,
            "a Moyal mode is mu -- the "
            "density peaks at the location "
            f"and falls from there, here {params}",
            [(mean,
              "the mean quoted as the mode "
              "-- the density peaks at mu, "
              "not at the mean"),
             (median,
              "the median quoted as the mode "
              "-- the density peaks at mu, "
              "not at the median")])
    return results


def extract_moyal(content: str) -> list[dict]:
    """Stated Moyal claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_moyal(step.content)
        results.append({
            "step": step,
            "moyal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def moyal(traces, *,
          agent_name: str | None = None,
          tag: str | None = None,
          limit: int = 10) -> dict:
    """Audit output steps for wrong Moyal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in MOYAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "moyal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["moyal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["moyal_claims_checked"] += checked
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
                "moyal_claims_checked": checked,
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
        checked = agent["moyal_claims_checked"]
        by_agent.append({
            **agent, "moyal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["moyal_error_rate"] is None,
        -(a["moyal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_moyal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_moyal_claims": steps_with_claims,
        "moyal_claims_checked": claims_checked,
        "moyal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "moyal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Moyal probability, mean, "
            "variance, sd, median, mode and "
            "skewness claims in output steps are "
            "recomputed from location mu and "
            "scale sigma stated with them "
            "(parameterization: density "
            "exp(-(z + exp(-z))/2)/(sqrt(2 pi) "
            "sigma), CDF erfc(exp(-z/2)/sqrt(2)), "
            "z = (x - mu)/sigma) -- mu = 0, "
            "sigma = 1 has mean 1.2704, "
            "variance 4.9348, sd 2.2214, median "
            "0.7876, mode 0, skewness 1.5351, "
            "P(X <= 0) = 0.3173, P(X <= 1) = "
            "0.5442 and P(X > 1) = 0.4558, not "
            "the normal mean/median 0, skewness "
            "0 or CDF 0.8413, and not the Gumbel "
            "mean 0.5772, variance 1.6449, sd "
            "1.2825, median 0.3665, skewness "
            "1.1395 or CDF 0.6922, however "
            "grounded. Conditional sentences "
            "are not parsed. The judge checks "
            "that numbers appear in evidence, "
            "never recomputes the Moyal CDF "
            "erfc(exp(-z/2)/sqrt(2)), so wrong "
            "Moyal maths passes judging "
            "whenever its numbers are grounded "
            "-- judge_passed=true on a worst "
            "step is exactly that case. Correct "
            "claims are counted, so the rate is "
            "null -- not zero -- when none was "
            "stated."),
    }
