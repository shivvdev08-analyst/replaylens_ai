"""Half-t audit: folded Student's t, X = sigma*|T_nu|.

Parameterization used here, stated explicitly
because sources differ: degrees of freedom
nu > 0, scale sigma > 0, support x >= 0,
density f(x) = 2*t_pdf(x/sigma; nu)/sigma,
CDF F(x) = 2*T_nu(x/sigma) - 1 for x >= 0
(folding counts the t mass between -x and
x). Raw moments E[(X/sigma)^k] =
nu^(k/2)*Gamma((k+1)/2)*Gamma((nu-k)/2) /
(sqrt(pi)*Gamma(nu/2)) exist only for
k < nu: the mean needs nu > 1, variance/sd
nu > 2, skewness nu > 3 -- a finite claim
where the moment does not exist is
impossible. Median sigma*t-quantile(0.75)
(the folded CDF reaches 0.5 where the plain
t CDF reaches 0.75), mode 0 (density peaks
at the fold). nu = 3, sigma = 1: mean
1.1027 (not the plain t mean 0, not the
half-normal mean 0.7979), variance 1.7841
(E[X^2] = 3, not the variance), sd 1.3357,
median 0.7649 (not 0, not the half-normal
median 0.6745), mode 0, P(X <= 1) = 0.6090
(not the plain t CDF 0.8045, not the
half-normal CDF 0.6827), P(X > 1) = 0.3910,
density at 1 is 0.4135. nu = 5, sigma = 1:
mean 0.9490, variance 0.7660, sd 0.8752,
median 0.7267, skewness 2.5496,
P(X <= 1) = 0.6368. nu = 1 is exactly
half-Cauchy: median sigma, no mean.
nu = 2: mean sqrt(2)*sigma, no variance.
Sentence must say half-t (or half
Student's t) distribution/distributed/
variable and state both degrees of freedom
nu and scale sigma; bare HalfT(3, 1),
plain Student's t, half-normal,
half-Cauchy and conditional sentences are
not parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType
from .student_t import _betainc

HALF_T_KINDS = (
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
    r"\bhalf[-\s]*(?:student'?s?\s+)?t(?![a-z])[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_NU_RES = (
    re.compile(
        rf"degrees\s+of\s+freedom\s*(?:nu|ν|df)?\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bnu\b|ν)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?P<value>{_NUM})\s+degrees\s+of\s+freedom",
        re.IGNORECASE),
    re.compile(
        rf"\bdf\s*(?:is|=|:)\s*(?P<value>{_NUM})",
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

# Half-normal skewness sqrt(2)(4-pi)/(pi-2)^1.5,
# the nu -> infinity limit quoted too early.
_HN_SKEWNESS = 0.9952717464311565
_HN_MEDIAN_FACTOR = 0.6744897501960817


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


def _t_cdf(z, nu):
    """Plain Student's t CDF (regularised beta)."""
    if z == 0:
        return 0.5
    xb = nu / (nu + z * z)
    ib = _betainc(nu / 2.0, 0.5, xb)
    return 1.0 - 0.5 * ib if z > 0 else 0.5 * ib


def _cdf(x, nu, sigma):
    if x < 0:
        return 0.0
    return 2.0 * _t_cdf(x / sigma, nu) - 1.0


def _density(x, nu, sigma):
    if x < 0:
        return 0.0
    z = x / sigma
    log_t_pdf = (
        math.lgamma((nu + 1.0) / 2.0)
        - math.lgamma(nu / 2.0)
        - 0.5 * math.log(nu * math.pi)
        - ((nu + 1.0) / 2.0)
        * math.log1p(z * z / nu))
    return 2.0 * math.exp(log_t_pdf) / sigma


def _prob(op, x, nu, sigma):
    if op == "=":
        return 0.0
    cdf = _cdf(x, nu, sigma)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _raw_moment(k, nu):
    """E[(X/sigma)^k], only called for k < nu."""
    return math.exp(
        (k / 2.0) * math.log(nu)
        + math.lgamma((k + 1.0) / 2.0)
        + math.lgamma((nu - k) / 2.0)
        - 0.5 * math.log(math.pi)
        - math.lgamma(nu / 2.0))


def _median(nu, sigma):
    """sigma * t-quantile at 0.75, by bisection."""
    lo, hi = 0.0, 1.0
    while _t_cdf(hi, nu) < 0.75:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_cdf(mid, nu) < 0.75:
            lo = mid
        else:
            hi = mid
    return sigma * 0.5 * (lo + hi)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    nu_match = _param(sentence, _NU_RES)
    sigma_match = _param(sentence, _SIGMA_RES)
    if nu_match is None or sigma_match is None:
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
    nu = _num(nu_match.group("value"))
    sigma = _num(sigma_match.group("value"))
    if nu <= 0 or sigma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"degrees of freedom nu = {_fmt(nu)} and "
            f"scale sigma = {_fmt(sigma)} are "
            "impossible together: a half-t needs "
            "nu > 0 and scale sigma > 0")]
    params = (f"degrees of freedom nu = {_fmt(nu)}, "
              f"scale sigma = {_fmt(sigma)}")
    median = _median(nu, sigma)
    mode = 0.0
    # Moments exist only below the tail index.
    mean = sigma * _raw_moment(1, nu) if nu > 1 else None
    second = (sigma ** 2 * _raw_moment(2, nu)
              if nu > 2 else None)
    variance = (second - mean ** 2
                if nu > 2 else None)
    sd = math.sqrt(variance) if nu > 2 else None
    skewness = None
    if nu > 3:
        m1 = _raw_moment(1, nu)
        m2 = _raw_moment(2, nu)
        m3 = _raw_moment(3, nu)
        skewness = ((m3 - 3.0 * m2 * m1 + 2.0 * m1 ** 3)
                    / (m2 - m1 ** 2) ** 1.5)
    # Half-normal values with the same sigma (the
    # nu -> infinity limit) and other trap values.
    hn_mean = sigma * math.sqrt(2.0 / math.pi)
    hn_variance = sigma ** 2 * (1.0 - 2.0 / math.pi)
    hn_sd = sigma * math.sqrt(1.0 - 2.0 / math.pi)
    hn_median = sigma * _HN_MEDIAN_FACTOR

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, nu, sigma)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        t_cdf = _t_cdf(x / sigma, nu)
        hn_cdf = (math.erf(x / (sigma * math.sqrt(2.0)))
                  if x >= 0 else None)
        hc_cdf = ((2.0 / math.pi) * math.atan(x / sigma)
                  if x >= 0 else None)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a half-t CDF is 2*T_nu(x/sigma) - 1 "
            f"for x >= 0, here {params}",
            [(_density(x, nu, sigma)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a half-t variable "
              "is continuous, so P(X = x) = 0 at "
              "every point"),
             (t_cdf
              if op in ("<=", "≤", "<") else None,
              "the plain Student's t CDF "
              "T_nu(x/sigma) quoted -- folding "
              "counts the t mass between -x and "
              "x, so the half-t CDF is "
              "2*T_nu(x/sigma) - 1"),
             (1.0 - t_cdf
              if op in (">=", "≥", ">") else None,
              "the plain Student's t survival "
              "1 - T_nu(x/sigma) quoted -- the "
              "folded tail also collects the "
              "mass below -x, so it is "
              "2*(1 - T_nu(x/sigma))"),
             (hn_cdf
              if op in ("<=", "≤", "<") else None,
              "the half-normal CDF "
              "erf(x/(sigma*sqrt(2))) quoted -- "
              "that is only the nu -> infinity "
              "limit; the half-t CDF is "
              "2*T_nu(x/sigma) - 1"),
             (1.0 - hn_cdf
              if op in (">=", "≥", ">")
              and hn_cdf is not None else None,
              "the half-normal survival quoted "
              "-- that is only the nu -> "
              "infinity limit; the half-t tail "
              "is 2*(1 - T_nu(x/sigma))"),
             (hc_cdf
              if op in ("<=", "≤", "<") else None,
              "the half-Cauchy CDF "
              "(2/pi) arctan(x/sigma) quoted -- "
              "that is only the nu = 1 case; "
              "the half-t CDF is "
              "2*T_nu(x/sigma) - 1"),
             (1.0 - hc_cdf
              if op in (">=", "≥", ">")
              and hc_cdf is not None else None,
              "the half-Cauchy survival quoted "
              "-- that is only the nu = 1 "
              "case; the half-t tail is "
              "2*(1 - T_nu(x/sigma))"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)

    # (match, kind, label, finite value or None,
    #  existence threshold, workings, traps)
    moment_claims = (
        (mean_match, "wrong_mean", "mean", mean, 1,
         "a half-t mean is sigma times the raw "
         "first moment of |T_nu|, here " + params,
         [(hn_mean,
           "the half-normal mean sigma*sqrt(2/pi) "
           "quoted as the mean -- that is only "
           "the nu -> infinity limit; the "
           "half-t mean is larger at finite nu"),
          (0.0,
           "0 quoted as the mean -- that is the "
           "plain Student's t mean (and the "
           "half-t mode); folding |T_nu| at 0 "
           "pushes the mean above 0"),
          (median,
           "the median quoted as the mean -- "
           "the heavy right tail pulls the "
           "mean above the median"),
          (sigma,
           "the scale sigma quoted as the mean "
           "-- sigma is the scale, not the "
           "folded mean")]),
        (variance_match, "wrong_variance", "variance",
         variance, 2,
         "a half-t variance is E[X^2] - mean^2, "
         "here " + params,
         [(second,
           "E[X^2] quoted as the variance -- "
           "that is also the plain Student's t "
           "variance sigma^2*nu/(nu-2); "
           "subtract mean^2 to get the "
           "half-t variance"),
          (hn_variance,
           "the half-normal variance "
           "sigma^2*(1 - 2/pi) quoted as the "
           "variance -- that is only the "
           "nu -> infinity limit"),
          (sd,
           "the standard deviation quoted as "
           "the variance -- the variance is "
           "its square"),
          (sigma ** 2,
           "sigma^2 quoted as the variance -- "
           "sigma is the scale, and the "
           "variance is E[X^2] - mean^2")]),
        (sd_match, "wrong_sd", "standard deviation",
         sd, 2,
         "a half-t standard deviation is the "
         "square root of E[X^2] - mean^2, "
         "here " + params,
         [(math.sqrt(second) if second is not None
           else None,
           "sqrt(E[X^2]) quoted as the "
           "standard deviation -- that is "
           "also the plain Student's t sd "
           "sigma*sqrt(nu/(nu-2)); the half-t "
           "sd subtracts mean^2 first"),
          (hn_sd,
           "the half-normal standard "
           "deviation sigma*sqrt(1 - 2/pi) "
           "quoted -- that is only the "
           "nu -> infinity limit"),
          (variance,
           "the variance quoted as the "
           "standard deviation -- the sd is "
           "its square root"),
          (sigma,
           "the scale sigma quoted as the "
           "standard deviation -- sigma is "
           "the scale, not the sd")]),
        (skewness_match, "wrong_skewness", "skewness",
         skewness, 3,
         "a half-t skewness comes from the raw "
         "moments up to order 3, here " + params,
         [(0.0,
           "0 quoted as the skewness -- that "
           "is the plain Student's t skewness "
           "(symmetric); folding at 0 makes "
           "the half-t right-skewed"),
          (_HN_SKEWNESS,
           "the half-normal skewness quoted "
           "-- that is only the nu -> "
           "infinity limit; the half-t "
           "skewness is larger at finite nu")]),
    )
    for (match, kind, label, finite, threshold,
         workings, traps) in moment_claims:
        if match is None:
            continue
        if match.group("infinite"):
            if finite is None:
                results.append(
                    {"kind": None, "claim": claim})
            else:
                results.append(_issue(
                    kind, claim,
                    f"the {label} is not infinite "
                    f"or undefined here: {params} "
                    f"has nu > {threshold}, so the "
                    f"{label} is finite and equals "
                    f"{_fmt(finite)}"))
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if finite is None:
            trap = _trap_text(
                claimed, 0.001, float("inf"), traps)
            if not trap and label == "mean" \
                    and abs(claimed - median) <= 0.001:
                trap = (" -- the claimed value is "
                        "the median quoted as the "
                        "mean; the mean itself "
                        "does not exist")
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite {label} of "
                f"{_fmt(claimed)} is impossible: "
                f"a half-t {label} exists only "
                f"for nu > {threshold}, here "
                f"{params} -- the tail decays "
                "like x^-(nu+1), so that moment "
                f"diverges{trap}"))
            continue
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
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(claimed)} is "
                "impossible: half-t support "
                "starts at 0"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a half-t median is sigma times "
                "the plain t 0.75-quantile, "
                f"here {params}",
                [(0.0,
                  "0 quoted as the median -- that "
                  "is the plain Student's t "
                  "median (and the half-t mode); "
                  "half the folded mass sits "
                  "above the median"),
                 (hn_median,
                  "the half-normal median "
                  "sigma*0.6745 quoted as the "
                  "median -- that is only the "
                  "nu -> infinity limit"),
                 (mean,
                  "the mean quoted as the median "
                  "-- the heavy right tail pulls "
                  "the mean above the median"),
                 (sigma,
                  "the scale sigma quoted as the "
                  "median -- that is the "
                  "half-Cauchy (nu = 1) median; "
                  "at this nu the median is "
                  "sigma times the t "
                  "0.75-quantile")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: half-t support "
                "starts at 0"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, mode, claim, approx,
                "a half-t mode is 0 -- the "
                "density peaks at the fold and "
                f"falls from there, here {params}",
                [(mean,
                  "the mean quoted as the mode "
                  "-- the density peaks at 0, "
                  "not at the mean"),
                 (median,
                  "the median quoted as the mode "
                  "-- the density peaks at 0, "
                  "not at the median"),
                 (sigma,
                  "the scale sigma quoted as the "
                  "mode -- sigma is the scale; "
                  "the density peaks at 0")])
    return results


def extract_half_t(content: str) -> list[dict]:
    """Stated half-t claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_half_t(step.content)
        results.append({
            "step": step,
            "half_t_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def half_t(traces, *,
           agent_name: str | None = None,
           tag: str | None = None,
           limit: int = 10) -> dict:
    """Audit output steps for wrong half-t maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in HALF_T_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "half_t_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["half_t_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["half_t_claims_checked"] += checked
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
                "half_t_claims_checked": checked,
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
        checked = agent["half_t_claims_checked"]
        by_agent.append({
            **agent, "half_t_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["half_t_error_rate"] is None,
        -(a["half_t_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_half_t_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_half_t_claims": steps_with_claims,
        "half_t_claims_checked": claims_checked,
        "half_t_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "half_t_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated half-t probability, mean, "
            "variance, sd, median, mode and "
            "skewness claims in output steps are "
            "recomputed from degrees of freedom "
            "nu and scale sigma stated with them "
            "(parameterization: density "
            "2*t_pdf(x/sigma; nu)/sigma, CDF "
            "2*T_nu(x/sigma) - 1, x >= 0) -- "
            "nu = 3, sigma = 1 has mean 1.1027, "
            "variance 1.7841, sd 1.3357, median "
            "0.7649, mode 0, P(X <= 1) = 0.6090 "
            "and P(X > 1) = 0.3910, not the "
            "plain Student's t mean/median 0 or "
            "CDF 0.8045, not the half-normal "
            "mean 0.7979, median 0.6745, "
            "variance 0.3634, sd 0.6028 or CDF "
            "0.6827, and no finite mean at "
            "nu <= 1, variance/sd at nu <= 2 or "
            "skewness at nu <= 3, however "
            "grounded -- the tail decays like "
            "x^-(nu+1). Conditional sentences "
            "are not parsed. The judge checks "
            "that numbers appear in evidence, "
            "never recomputes the half-t CDF "
            "2*T_nu(x/sigma) - 1, so wrong "
            "half-t maths passes judging "
            "whenever its numbers are grounded "
            "-- judge_passed=true on a worst "
            "step is exactly that case. Correct "
            "claims are counted, so the rate is "
            "null -- not zero -- when none was "
            "stated."),
    }
