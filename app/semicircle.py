"""Wigner semicircle audit: bounded, symmetric.

Parameterization used here, stated explicitly
because sources differ: centre/location mu
(any real), radius R > 0, support
[mu - R, mu + R], density
f(x) = 2 sqrt(R^2 - (x - mu)^2)/(pi R^2),
CDF F(x) = 1/2 + [t sqrt(1 - t^2) + asin(t)]/pi
with t = (x - mu)/R clamped to [-1, 1]; F = 0
below the support and 1 above it. The density
is a semicircle peaking at mu, so mean =
median = mode = mu, variance = R^2/4, sd =
R/2, skewness 0. mu = 0, R = 2: mean, median
and mode 0, variance 1 (not the uniform
variance R^2/3 = 1.3333 on the same support,
not the arcsine variance R^2/2 = 2, not R^2),
sd 1 (not the uniform sd 1.1547, not the
arcsine sd 1.4142, not R), skewness 0,
P(X <= 1) = 0.8045 (not the uniform CDF
0.75, not the arcsine CDF 0.6667),
P(X > 1) = 0.1955, P(X <= 2) = 1,
P(X <= -2) = 0, density at 0 is 1/pi =
0.3183. All moments are finite. Sentence must
say Wigner semicircle
distribution/distributed/variable and state
both centre mu and radius R; bare
Wigner(0, 2), plain uniform or arcsine and
conditional sentences are not parsed. "About"
widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

SEMICIRCLE_KINDS = (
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
    r"\bwigner[-\s]*semicircle[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_MU_RES = (
    re.compile(
        rf"\b(?:centre|center|location)\s+"
        rf"(?:parameter\s+)?(?:mu|μ)\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"\b(?:centre|center|location)\s+"
        rf"parameter\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\b(?:centre|center|location)\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_R_RES = (
    re.compile(
        rf"\bradius\s+(?:parameter\s+)?(?-i:R)\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"(?-i:\bR\b)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})"),
    re.compile(
        rf"\bradius\s+parameter\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bradius\s*"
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


def _cdf(x, mu, radius):
    t = (x - mu) / radius
    if t <= -1.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return 0.5 + (t * math.sqrt(1.0 - t * t)
                  + math.asin(t)) / math.pi


def _density(x, mu, radius):
    offset = x - mu
    if abs(offset) >= radius:
        return 0.0
    return (2.0 * math.sqrt(radius ** 2 - offset ** 2)
            / (math.pi * radius ** 2))


def _prob(op, x, mu, radius):
    if op == "=":
        return 0.0
    cdf = _cdf(x, mu, radius)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _uniform_cdf(x, mu, radius):
    return min(1.0, max(
        0.0, (x - (mu - radius)) / (2.0 * radius)))


def _arcsine_cdf(x, mu, radius):
    share = min(1.0, max(
        0.0, (x - (mu - radius)) / (2.0 * radius)))
    return 2.0 / math.pi * math.asin(math.sqrt(share))


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _param(sentence, _MU_RES)
    r_match = _param(sentence, _R_RES)
    if mu_match is None or r_match is None:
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
    radius = _num(r_match.group("value"))
    if radius <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"centre mu = {_fmt(mu)} and "
            f"radius R = {_fmt(radius)} are "
            "impossible together: a Wigner "
            "semicircle needs radius R > 0")]
    params = (f"centre mu = {_fmt(mu)}, "
              f"radius R = {_fmt(radius)}")
    mean = median = mode = mu
    variance = radius ** 2 / 4.0
    sd = radius / 2.0
    skewness = 0.0
    # Uniform and arcsine values on the same
    # support [mu - R, mu + R], the neighbouring
    # distributions quoted instead. Their mean,
    # median and skewness agree with the
    # semicircle's; their spread does not.
    uniform_variance = radius ** 2 / 3.0
    uniform_sd = 2.0 * radius / math.sqrt(12.0)
    arcsine_variance = radius ** 2 / 2.0
    arcsine_sd = radius / math.sqrt(2.0)

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, mu, radius)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        uniform_cdf = _uniform_cdf(x, mu, radius)
        arcsine_cdf = _arcsine_cdf(x, mu, radius)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a Wigner semicircle CDF is 1/2 + "
            "[t sqrt(1 - t^2) + asin(t)]/pi with "
            "t = (x - mu)/R clamped to [-1, 1], "
            f"here {params}",
            [(_density(x, mu, radius)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a Wigner "
              "semicircle variable is "
              "continuous, so P(X = x) = 0 at "
              "every point"),
             (uniform_cdf
              if op in ("<=", "≤", "<") else None,
              "the uniform CDF on "
              "[mu - R, mu + R] quoted -- the "
              "semicircle density peaks at mu, "
              "so its CDF is 1/2 + "
              "[t sqrt(1 - t^2) + asin(t)]/pi, "
              "not a straight line"),
             (1.0 - uniform_cdf
              if op in (">=", "≥", ">") else None,
              "the uniform survival on "
              "[mu - R, mu + R] quoted -- the "
              "semicircle tail is 1 - F(x) "
              "with F the semicircle CDF, "
              "not a straight line"),
             (arcsine_cdf
              if op in ("<=", "≤", "<") else None,
              "the arcsine CDF "
              "(2/pi) asin(sqrt((x - mu + R)"
              "/(2R))) quoted -- the arcsine "
              "density piles up at the "
              "endpoints, the semicircle "
              "density peaks at mu"),
             (1.0 - arcsine_cdf
              if op in (">=", "≥", ">") else None,
              "the arcsine survival quoted "
              "-- the arcsine density piles "
              "up at the endpoints, the "
              "semicircle density peaks at mu"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)

    # (match, kind, label, finite value, workings, traps)
    moment_claims = (
        (mean_match, "wrong_mean", "mean", mean,
         "a Wigner semicircle mean is the "
         "centre mu -- the density is "
         "symmetric about mu, here " + params,
         [(mu + radius,
           "the upper endpoint mu + R quoted "
           "as the mean -- the mean is the "
           "centre mu"),
          (mu - radius,
           "the lower endpoint mu - R quoted "
           "as the mean -- the mean is the "
           "centre mu")]),
        (variance_match, "wrong_variance", "variance",
         variance,
         "a Wigner semicircle variance is "
         "R^2/4, here " + params,
         [(uniform_variance,
           "the uniform variance R^2/3 on "
           "the same support quoted as the "
           "variance -- the semicircle "
           "density peaks at mu, so its "
           "variance is the smaller R^2/4"),
          (arcsine_variance,
           "the arcsine variance R^2/2 on "
           "the same support quoted as the "
           "variance -- the arcsine density "
           "piles up at the endpoints, so "
           "its variance is twice the "
           "semicircle R^2/4"),
          (radius ** 2,
           "R^2 quoted as the variance -- "
           "the semicircle variance is "
           "R^2/4, a quarter of that"),
          (sd,
           "the standard deviation quoted as "
           "the variance -- the variance is "
           "its square")]),
        (sd_match, "wrong_sd", "standard deviation",
         sd,
         "a Wigner semicircle standard "
         "deviation is R/2, here " + params,
         [(uniform_sd,
           "the uniform standard deviation "
           "2R/sqrt(12) on the same support "
           "quoted -- the semicircle sd is "
           "the smaller R/2"),
          (arcsine_sd,
           "the arcsine standard deviation "
           "R/sqrt(2) on the same support "
           "quoted -- the arcsine density "
           "piles up at the endpoints, so "
           "its sd exceeds the semicircle "
           "R/2"),
          (radius,
           "the radius R quoted as the "
           "standard deviation -- the "
           "semicircle sd is R/2, half "
           "the radius"),
          (variance,
           "the variance quoted as the "
           "standard deviation -- the sd is "
           "its square root")]),
        (skewness_match, "wrong_skewness", "skewness",
         skewness,
         "a Wigner semicircle is symmetric "
         "about mu, so its skewness is 0, "
         "here " + params,
         []),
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
                "Wigner semicircle moment is "
                "finite"))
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
            "a Wigner semicircle median is "
            "the centre mu -- half the mass "
            f"sits each side of mu, here {params}",
            [(mu + radius,
              "the upper endpoint mu + R "
              "quoted as the median -- the "
              "median is the centre mu"),
             (mu - radius,
              "the lower endpoint mu - R "
              "quoted as the median -- the "
              "median is the centre mu")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mode, claim, approx,
            "a Wigner semicircle mode is mu "
            "-- the semicircular density "
            "peaks at the centre and falls "
            f"to 0 at both endpoints, here {params}",
            [(mu + radius,
              "the upper endpoint mu + R "
              "quoted as the mode -- that is "
              "where an arcsine density "
              "peaks; the semicircle density "
              "is 0 there and peaks at mu"),
             (mu - radius,
              "the lower endpoint mu - R "
              "quoted as the mode -- that is "
              "where an arcsine density "
              "peaks; the semicircle density "
              "is 0 there and peaks at mu")])
    return results


def extract_semicircle(content: str) -> list[dict]:
    """Stated Wigner semicircle claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_semicircle(step.content)
        results.append({
            "step": step,
            "semicircle_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def semicircle(traces, *,
               agent_name: str | None = None,
               tag: str | None = None,
               limit: int = 10) -> dict:
    """Audit output steps for wrong semicircle maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in SEMICIRCLE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "semicircle_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["semicircle_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["semicircle_claims_checked"] += checked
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
                "semicircle_claims_checked": checked,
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
        checked = agent["semicircle_claims_checked"]
        by_agent.append({
            **agent, "semicircle_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["semicircle_error_rate"] is None,
        -(a["semicircle_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_semicircle_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_semicircle_claims": steps_with_claims,
        "semicircle_claims_checked": claims_checked,
        "semicircle_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "semicircle_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Wigner semicircle "
            "probability, mean, variance, sd, "
            "median, mode and skewness claims "
            "in output steps are recomputed "
            "from centre mu and radius R "
            "stated with them "
            "(parameterization: support "
            "[mu - R, mu + R], density "
            "2 sqrt(R^2 - (x - mu)^2)"
            "/(pi R^2), CDF 1/2 + "
            "[t sqrt(1 - t^2) + asin(t)]/pi, "
            "t = (x - mu)/R clamped) -- "
            "mu = 0, R = 2 has mean, median "
            "and mode 0, variance 1, sd 1, "
            "skewness 0, P(X <= 1) = 0.8045 "
            "and P(X > 1) = 0.1955, not the "
            "uniform variance 1.3333, sd "
            "1.1547 or CDF 0.75, and not the "
            "arcsine variance 2, sd 1.4142 "
            "or CDF 0.6667 on the same "
            "support, however grounded. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, "
            "never recomputes the semicircle "
            "CDF, so wrong semicircle maths "
            "passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst "
            "step is exactly that case. "
            "Correct claims are counted, so "
            "the rate is null -- not zero -- "
            "when none was stated."),
    }
