"""Raised cosine audit: bounded, symmetric, bell-shaped.

Parameterization used here, stated explicitly
because sources differ: centre/location mu
(any real), scale s > 0 (the half-width),
support [mu - s, mu + s], density
f(x) = [1 + cos(pi (x - mu)/s)]/(2s),
CDF F(x) = 1/2 [1 + (x - mu)/s
+ sin(pi (x - mu)/s)/pi], clamped to 0 below
the support and 1 above it. The density is a
raised cosine peaking at mu and falling to 0
at both endpoints, so mean = median = mode
= mu, variance = s^2 (1/3 - 2/pi^2)
= 0.13069 s^2, sd = 0.36151 s, skewness 0.
mu = 0, s = 2: mean, median and mode 0,
variance 0.5228 (not the triangular variance
s^2/6 = 0.6667 on the same support, not the
raised cosine variance s^2/4 = 1, not
the uniform variance s^2/3 = 1.3333, not
s^2), sd 0.7230 (not triangular 0.8165, not
semicircle 1, not uniform 1.1547, not s),
skewness 0, P(X <= 1) = 0.9092 (not the
triangular CDF 0.875, not the semicircle CDF
0.8045, not the uniform CDF 0.75),
P(X > 1) = 0.0908, P(X <= 2) = 1,
P(X <= -2) = 0, density at 0 is 1/s = 0.5.
All moments are finite. Sentence must say
raised cosine distribution/distributed/
variable and state both centre mu and scale
s; bare RaisedCosine(0, 2), plain triangular,
semicircle or uniform and conditional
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

RAISED_COSINE_KINDS = (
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
    r"\braised[-\s]*cosine[-\s]*"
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
_S_RES = (
    re.compile(
        rf"\b(?:scale|half[-\s]*width)\s+(?:parameter\s+)?(?-i:s)\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"(?-i:\bs\b)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})"),
    re.compile(
        rf"\b(?:scale|half[-\s]*width)\s+parameter\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\b(?:scale|half[-\s]*width)\s*"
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


def _cdf(x, mu, scale):
    t = (x - mu) / scale
    if t <= -1.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return 0.5 * (1.0 + t
                  + math.sin(math.pi * t) / math.pi)


def _density(x, mu, scale):
    offset = x - mu
    if abs(offset) > scale:
        return 0.0
    return (1.0 + math.cos(math.pi * offset / scale)) / (2.0 * scale)


def _prob(op, x, mu, scale):
    if op == "=":
        return 0.0
    cdf = _cdf(x, mu, scale)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _uniform_cdf(x, mu, scale):
    return min(1.0, max(
        0.0, (x - (mu - scale)) / (2.0 * scale)))


def _arcsine_cdf(x, mu, scale):
    share = min(1.0, max(
        0.0, (x - (mu - scale)) / (2.0 * scale)))
    return 2.0 / math.pi * math.asin(math.sqrt(share))


def _semicircle_cdf(x, mu, scale):
    t = (x - mu) / scale
    if t <= -1.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return 0.5 + (t * math.sqrt(1.0 - t * t)
                  + math.asin(t)) / math.pi


def _triangular_cdf(x, mu, scale):
    if x <= mu - scale:
        return 0.0
    if x >= mu + scale:
        return 1.0
    if x < mu:
        return (x - mu + scale) ** 2 / (2.0 * scale ** 2)
    return 1.0 - (mu + scale - x) ** 2 / (2.0 * scale ** 2)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _param(sentence, _MU_RES)
    s_match = _param(sentence, _S_RES)
    if mu_match is None or s_match is None:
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
    scale = _num(s_match.group("value"))
    if scale <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"centre mu = {_fmt(mu)} and "
            f"scale s = {_fmt(scale)} are "
            "impossible together: a raised "
            "cosine needs scale s > 0")]
    params = (f"centre mu = {_fmt(mu)}, "
              f"scale s = {_fmt(scale)}")
    mean = median = mode = mu
    variance = scale ** 2 * (1.0 / 3.0 - 2.0 / math.pi ** 2)
    sd = scale * math.sqrt(1.0 / 3.0 - 2.0 / math.pi ** 2)
    skewness = 0.0
    # Uniform and arcsine values on the same
    # support [mu - s, mu + s], the neighbouring
    # distributions quoted instead. Their mean,
    # median and skewness agree with the
    # raised cosine's; their spread does not.
    uniform_variance = scale ** 2 / 3.0
    uniform_sd = 2.0 * scale / math.sqrt(12.0)
    arcsine_variance = scale ** 2 / 2.0
    arcsine_sd = scale / math.sqrt(2.0)
    semicircle_variance = scale ** 2 / 4.0
    semicircle_sd = scale / 2.0
    triangular_variance = scale ** 2 / 6.0
    triangular_sd = scale / math.sqrt(6.0)

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, mu, scale)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        uniform_cdf = _uniform_cdf(x, mu, scale)
        arcsine_cdf = _arcsine_cdf(x, mu, scale)
        semicircle_cdf = _semicircle_cdf(x, mu, scale)
        triangular_cdf = _triangular_cdf(x, mu, scale)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a raised cosine CDF is 1/2 [1 + t "
            "+ sin(pi t)/pi] with "
            "t = (x - mu)/s clamped to [-1, 1], "
            f"here {params}",
            [(_density(x, mu, scale)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a raised "
              "cosine variable is "
              "continuous, so P(X = x) = 0 at "
              "every point"),
             (uniform_cdf
              if op in ("<=", "≤", "<") else None,
              "the uniform CDF on "
              "[mu - s, mu + s] quoted -- the "
              "raised cosine density peaks at "
              "mu, so its CDF is 1/2 [1 + t + "
              "sin(pi t)/pi], not a straight "
              "line"),
             (1.0 - uniform_cdf
              if op in (">=", "≥", ">") else None,
              "the uniform survival on "
              "[mu - s, mu + s] quoted -- the "
              "raised cosine tail is 1 - F(x) "
              "with F the raised cosine CDF, "
              "not a straight line"),
             (arcsine_cdf
              if op in ("<=", "≤", "<") else None,
              "the arcsine CDF "
              "(2/pi) asin(sqrt((x - mu + s)"
              "/(2s))) quoted -- the arcsine "
              "density piles up at the "
              "endpoints, the raised cosine "
              "density peaks at mu"),
             (1.0 - arcsine_cdf
              if op in (">=", "≥", ">") else None,
              "the arcsine survival quoted "
              "-- the arcsine density piles "
              "up at the endpoints, the "
              "raised cosine density peaks "
              "at mu"),
             (semicircle_cdf
              if op in ("<=", "≤", "<") else None,
              "the Wigner semicircle CDF on "
              "[mu - s, mu + s] quoted -- the "
              "raised cosine CDF is 1/2 [1 + t "
              "+ sin(pi t)/pi], which rises "
              "faster near mu"),
             (1.0 - semicircle_cdf
              if op in (">=", "≥", ">") else None,
              "the Wigner semicircle survival "
              "quoted -- the raised cosine "
              "tail is thinner near the "
              "endpoints"),
             (triangular_cdf
              if op in ("<=", "≤", "<") else None,
              "the triangular CDF on "
              "[mu - s, mu + s] quoted -- the "
              "raised cosine density is smooth "
              "at mu, not a tent peak"),
             (1.0 - triangular_cdf
              if op in (">=", "≥", ">") else None,
              "the triangular survival quoted "
              "-- the raised cosine tail is "
              "1 - F(x) with F its own CDF"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)

    # (match, kind, label, finite value, workings, traps)
    moment_claims = (
        (mean_match, "wrong_mean", "mean", mean,
         "a raised cosine mean is the "
         "centre mu -- the density is "
         "symmetric about mu, here " + params,
         [(mu + scale,
           "the upper endpoint mu + s quoted "
           "as the mean -- the mean is the "
           "centre mu"),
          (mu - scale,
           "the lower endpoint mu - s quoted "
           "as the mean -- the mean is the "
           "centre mu")]),
        (variance_match, "wrong_variance", "variance",
         variance,
         "a raised cosine variance is "
         "s^2 (1/3 - 2/pi^2), here " + params,
         [(uniform_variance,
           "the uniform variance s^2/3 on "
           "the same support quoted as the "
           "variance -- the raised cosine "
           "density peaks at mu and vanishes "
           "at the endpoints, so its variance "
           "is the smaller s^2 (1/3 - 2/pi^2)"),
          (arcsine_variance,
           "the arcsine variance s^2/2 on "
           "the same support quoted as the "
           "variance -- the arcsine density "
           "piles up at the endpoints, so "
           "its variance far exceeds the "
           "raised cosine s^2 (1/3 - 2/pi^2)"),
          (semicircle_variance,
           "the Wigner semicircle variance "
           "s^2/4 on the same support quoted "
           "as the variance -- the raised "
           "cosine variance is the smaller "
           "s^2 (1/3 - 2/pi^2)"),
          (triangular_variance,
           "the triangular variance s^2/6 on "
           "the same support quoted as the "
           "variance -- the raised cosine "
           "density vanishes smoothly at the "
           "endpoints, so its variance is "
           "smaller still"),
          (scale ** 2,
           "s^2 quoted as the variance -- "
           "the raised cosine variance is "
           "s^2 (1/3 - 2/pi^2), about an "
           "eighth of that"),
          (sd,
           "the standard deviation quoted as "
           "the variance -- the variance is "
           "its square")]),
        (sd_match, "wrong_sd", "standard deviation",
         sd,
         "a raised cosine standard "
         "deviation is 0.36151 s, here " + params,
         [(uniform_sd,
           "the uniform standard deviation "
           "2s/sqrt(12) on the same support "
           "quoted -- the raised cosine sd "
           "is the smaller 0.36151 s"),
          (arcsine_sd,
           "the arcsine standard deviation "
           "s/sqrt(2) on the same support "
           "quoted -- the arcsine density "
           "piles up at the endpoints, so "
           "its sd exceeds the raised "
           "cosine 0.36151 s"),
          (semicircle_sd,
           "the Wigner semicircle standard "
           "deviation s/2 on the same support "
           "quoted -- the raised cosine sd "
           "is the smaller 0.36151 s"),
          (triangular_sd,
           "the triangular standard "
           "deviation s/sqrt(6) on the same "
           "support quoted -- the raised "
           "cosine sd is the smaller "
           "0.36151 s"),
          (scale,
           "the scale s quoted as the "
           "standard deviation -- the "
           "raised cosine sd is 0.36151 s, "
           "well under the scale"),
          (variance,
           "the variance quoted as the "
           "standard deviation -- the sd is "
           "its square root")]),
        (skewness_match, "wrong_skewness", "skewness",
         skewness,
         "a raised cosine is symmetric "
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
                "raised cosine moment is "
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
            "a raised cosine median is "
            "the centre mu -- half the mass "
            f"sits each side of mu, here {params}",
            [(mu + scale,
              "the upper endpoint mu + s "
              "quoted as the median -- the "
              "median is the centre mu"),
             (mu - scale,
              "the lower endpoint mu - s "
              "quoted as the median -- the "
              "median is the centre mu")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mode, claim, approx,
            "a raised cosine mode is mu "
            "-- the raised cosine density "
            "peaks at the centre and falls "
            f"to 0 at both endpoints, here {params}",
            [(mu + scale,
              "the upper endpoint mu + s "
              "quoted as the mode -- that is "
              "where an arcsine density "
              "peaks; the raised cosine density "
              "is 0 there and peaks at mu"),
             (mu - scale,
              "the lower endpoint mu - s "
              "quoted as the mode -- that is "
              "where an arcsine density "
              "peaks; the raised cosine density "
              "is 0 there and peaks at mu")])
    return results


def extract_raised_cosine(content: str) -> list[dict]:
    """Stated raised cosine claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_raised_cosine(step.content)
        results.append({
            "step": step,
            "raised_cosine_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def raised_cosine(traces, *,
               agent_name: str | None = None,
               tag: str | None = None,
               limit: int = 10) -> dict:
    """Audit output steps for wrong raised cosine maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in RAISED_COSINE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "raised_cosine_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["raised_cosine_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["raised_cosine_claims_checked"] += checked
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
                "raised_cosine_claims_checked": checked,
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
        checked = agent["raised_cosine_claims_checked"]
        by_agent.append({
            **agent, "raised_cosine_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["raised_cosine_error_rate"] is None,
        -(a["raised_cosine_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_raised_cosine_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_raised_cosine_claims": steps_with_claims,
        "raised_cosine_claims_checked": claims_checked,
        "raised_cosine_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "raised_cosine_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated raised cosine "
            "probability, mean, variance, sd, "
            "median, mode and skewness claims "
            "in output steps are recomputed "
            "from centre mu and scale s "
            "stated with them "
            "(parameterization: support "
            "[mu - s, mu + s], density "
            "[1 + cos(pi (x - mu)/s)]/(2s), "
            "CDF 1/2 [1 + t + sin(pi t)/pi], "
            "t = (x - mu)/s clamped) -- "
            "mu = 0, s = 2 has mean, median "
            "and mode 0, variance 0.5228, "
            "sd 0.7230, skewness 0, "
            "P(X <= 1) = 0.9092 and "
            "P(X > 1) = 0.0908, not the "
            "triangular variance 0.6667, sd "
            "0.8165 or CDF 0.875, not the "
            "semicircle variance 1, sd 1 or "
            "CDF 0.8045, and not the uniform "
            "variance 1.3333, sd 1.1547 or "
            "CDF 0.75 on the same "
            "support, however grounded. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, "
            "never recomputes the raised cosine "
            "CDF, so wrong raised cosine maths "
            "passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst "
            "step is exactly that case. "
            "Correct claims are counted, so "
            "the rate is null -- not zero -- "
            "when none was stated."),
    }
