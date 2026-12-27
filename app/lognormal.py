"""Lognormal audit: mu is the mean of ln X, not of X.

A lognormal variable X is positive with ln X normal
with mean mu and sd sigma. Mu and sigma describe the
log, so they are not the mean and sd of X itself:
"lognormal distribution with mu = 1, sigma = 0.5, so
the mean is 1" passes judging whenever 1 is grounded,
even though the mean is exp(mu + sigma^2/2) = 3.080.
The median is exp(mu) = 2.718 (half of X lies below
it, since half of ln X lies below mu), the mode is
exp(mu - sigma^2) = 2.117 -- so mode < median < mean,
the right skew -- the variance is
(exp(sigma^2) - 1) exp(2mu + sigma^2) = 2.695 (not
sigma^2 = 0.25), P(X <= 4.482) = Phi((ln 4.482 - 1)
/ 0.5) = Phi(1) = 0.8413 (not the normal
Phi((4.482 - 1) / 0.5), essentially 1 -- that forgets
to take the log first), and quoting the density
f(2.718) = 0.2935 as P(X = 2.718) confuses a density
with a point probability (always 0).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from mu and
sigma stated in the same sentence.

Kinds: wrong_probability, wrong_density, wrong_mean,
wrong_variance, wrong_standard_deviation,
wrong_median, wrong_mode, invalid_configuration
(sigma <= 0, probability outside [0, 1], non-positive
mean/median/mode, negative variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "lognormal distribution"/"log-normal
distributed" (etc.) and state mu plus sigma with the
claim -- a bare Lognormal(a, b) pair is not parsed,
because some texts give the mean and sd of X itself
instead of mu and sigma; conditional sentences are
not parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

LOGNORMAL_KINDS = (
    "wrong_probability", "wrong_density",
    "wrong_mean", "wrong_variance",
    "wrong_standard_deviation", "wrong_median",
    "wrong_mode", "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"memoryless|given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"log-?normal\s*(?:distribution|distributed)",
    re.IGNORECASE)
_MU_RES = (
    re.compile(
        rf"(?:log-?mean|mean\s+of\s+(?:the\s+)?log)"
        rf"\s*(?:mu|μ)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_SIGMA_RES = (
    re.compile(
        rf"(?:log-?(?:sd|standard\s+deviation)|"
        rf"(?:sd|standard\s+deviation)\s+of\s+"
        rf"(?:the\s+)?log)\s*(?:sigma|σ)?\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"(?:\bsigma\b|σ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_DENSITY_RES = (
    re.compile(
        rf"\bf\(\s*(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)\s*"
        rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"density\s+(?:at\s+)?(?:x\s*=\s*)?(?P<x>{_NUM})"
        rf"\s*(?:is|was|=|:)\s*{_APPROX}(?P<value>{_NUM})",
        re.IGNORECASE),
)
_NOT_LOG = r"(?<!log )(?<!log-)"
_MEAN_RE = re.compile(
    _NOT_LOG + r"\bmean\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_VARIANCE_RE = re.compile(
    _NOT_LOG + r"\bvariance\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_SD_RE = re.compile(
    _NOT_LOG +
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
    if abs(claimed - expected) <= tolerance:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(tolerance, 0.000001), expected, traps)
    results.append(_issue(kind, claim, detail))


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _cdf(x, mu, sigma):
    if x <= 0.0:
        return 0.0
    return _phi((math.log(x) - mu) / sigma)


def _density(x, mu, sigma):
    if x <= 0.0:
        return 0.0
    z = (math.log(x) - mu) / sigma
    return (math.exp(-0.5 * z * z)
            / (x * sigma * math.sqrt(2.0 * math.pi)))


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _first(_MU_RES, sentence)
    sigma_match = _first(_SIGMA_RES, sentence)
    if mu_match is None or sigma_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    density_matches = [
        m for pat in _DENSITY_RES
        for m in pat.finditer(sentence)]
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and not density_matches
            and mean_match is None
            and variance_match is None and sd_match is None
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
            f"mu = {_fmt(mu)}, sigma = {_fmt(sigma)} "
            "is impossible: sigma is the sd of ln X "
            "and must be positive")]
    s2 = sigma ** 2
    median = math.exp(mu)
    mean = math.exp(mu + s2 / 2.0)
    mode = math.exp(mu - s2)
    variance = (math.exp(s2) - 1.0) * math.exp(2.0 * mu + s2)
    sd = math.sqrt(variance)

    for m in px_matches:
        op, raw_x, raw = (m.group("op"), m.group("x"),
                          m.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        if op == "=":
            expected = 0.0
        elif op in ("<=", "≤", "<"):
            expected = _cdf(x, mu, sigma)
        else:
            expected = 1.0 - _cdf(x, mu, sigma)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        density = _density(x, mu, sigma)
        normal_trap = _phi((x - mu) / sigma)
        if op in (">", ">=", "≥"):
            normal_trap = 1.0 - normal_trap
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"lognormal distribution with mu = "
            f"{_fmt(mu)}, sigma = {_fmt(sigma)}: "
            "P(X <= x) = Phi((ln x - mu) / sigma), "
            "and 0 for x <= 0",
            [(density if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (normal_trap if op != "=" else None,
              "the normal answer Phi((x - mu) / "
              "sigma) -- mu and sigma describe ln X, "
              "so x must be logged first: "
              "Phi((ln x - mu) / sigma)"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the two tails sum to 1")],
            percent="%" in raw)
    for m in density_matches:
        x, raw = _num(m.group("x")), m.group("value")
        label = f"the density f({_fmt(x)})"
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a density of {_fmt(_num(raw))} is "
                "impossible: densities are never negative "
                f"(here {label} = "
                f"{_fmt(_density(x, mu, sigma))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, mu, sigma), claim, approx,
            "a lognormal density is exp(-(ln x - "
            "mu)^2 / (2 sigma^2)) / (x sigma "
            "sqrt(2 pi)) for x > 0, 0 at or below 0 "
            "-- the 1/x factor is the log Jacobian",
            [(_cdf(x, mu, sigma),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (math.exp(-0.5 * ((math.log(x) - mu) / sigma) ** 2)
              / (sigma * math.sqrt(2.0 * math.pi))
              if x > 0 else None,
              "the normal density of ln x quoted as "
              "the density of x -- changing variables "
              "from ln x to x divides by x")])
    if mean_match is not None:
        raw = mean_match.group("value")
        if _num(raw) <= 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(_num(raw))} is "
                "impossible: a lognormal variable is "
                "positive, so its mean exp(mu + "
                f"sigma^2/2) = {_fmt(mean)} is positive"))
        else:
            _check(
                results, "wrong_mean", "the mean", raw,
                mean, claim, approx,
                "a lognormal mean is exp(mu + "
                f"sigma^2/2) = exp({_fmt(mu)} + "
                f"{_fmt(s2 / 2.0)})",
                [(mu if mu != mean else None,
                  "mu quoted as the mean -- mu is the "
                  "mean of ln X, not of X; exponentiate "
                  "and add sigma^2/2 in the exponent: "
                  "exp(mu + sigma^2/2)"),
                 (median if median != mean else None,
                  "the median exp(mu) quoted as the "
                  "mean -- the right skew pulls the "
                  "mean above the median by the factor "
                  "exp(sigma^2/2)"),
                 (math.exp(mu + s2),
                  "exp(mu + sigma^2) quoted as the "
                  "mean -- the exponent adds half of "
                  "sigma^2, not all of it")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                "negative (here variance = "
                f"{_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "a lognormal variance is "
                "(exp(sigma^2) - 1) exp(2mu + sigma^2)",
                [(s2 if s2 != variance else None,
                  "sigma^2 quoted as the variance -- "
                  "that is the variance of ln X; the "
                  "variance of X is (exp(sigma^2) - 1) "
                  "exp(2mu + sigma^2)"),
                 ((math.exp(s2) - 1.0) * math.exp(2.0 * mu),
                  "(exp(sigma^2) - 1) exp(2mu) quoted "
                  "as the variance -- the second factor "
                  "is exp(2mu + sigma^2), the mean "
                  "squared, not exp(2mu)"),
                 (mean ** 2 if mean ** 2 != variance
                  else None,
                  "the mean squared quoted as the "
                  "variance -- variance is "
                  "E[X^2] - mean^2, not mean^2")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd,
                claim, approx,
                "the sd of a lognormal is sqrt((exp("
                "sigma^2) - 1) exp(2mu + sigma^2))",
                [(sigma if sigma != sd else None,
                  "sigma quoted as the sd -- sigma is "
                  "the sd of ln X, not of X"),
                 (variance if variance != sd else None,
                  "the variance quoted as the standard "
                  "deviation -- the sd is its square root")])
    if median_match is not None:
        raw = median_match.group("value")
        if _num(raw) <= 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                "impossible: a lognormal variable is "
                f"positive (here the median is "
                f"{_fmt(median)})"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a lognormal median is exp(mu): half "
                "of ln X lies below mu, so half of X "
                "lies below exp(mu)",
                [(mu if mu != median else None,
                  "mu quoted as the median -- mu is "
                  "the median of ln X; exponentiate "
                  "it: the median of X is exp(mu)"),
                 (mean if mean != median else None,
                  "the mean quoted as the median -- "
                  "the right skew puts the mean above "
                  "the median exp(mu)")])
    if mode_match is not None:
        raw = mode_match.group("value")
        if _num(raw) <= 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(_num(raw))} is "
                "impossible: a lognormal variable is "
                "positive"))
        else:
            _check(
                results, "wrong_mode", "the mode", raw,
                mode, claim, approx,
                "a lognormal density peaks at "
                "exp(mu - sigma^2), below the median "
                "exp(mu) and the mean "
                "exp(mu + sigma^2/2)",
                [(median if median != mode else None,
                  "the median exp(mu) quoted as the "
                  "mode -- the 1/x in the density "
                  "shifts the peak down to "
                  "exp(mu - sigma^2)"),
                 (mean if mean != mode else None,
                  "the mean quoted as the mode -- "
                  "mode < median < mean for a "
                  "lognormal")])
    return results


def extract_lognormal(content: str) -> list[dict]:
    """Stated lognormal-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_lognormal(step.content)
        results.append({
            "step": step,
            "lognormal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def lognormal(traces, *,
              agent_name: str | None = None,
              tag: str | None = None,
              limit: int = 10) -> dict:
    """Audit output steps for wrong lognormal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in LOGNORMAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "lognormal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["lognormal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["lognormal_claims_checked"] += checked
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
                "lognormal_claims_checked": checked,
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
        checked = agent["lognormal_claims_checked"]
        by_agent.append({
            **agent, "lognormal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["lognormal_error_rate"] is None,
        -(a["lognormal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_lognormal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_lognormal_claims": steps_with_claims,
        "lognormal_claims_checked": claims_checked,
        "lognormal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "lognormal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated lognormal tail/point-probability, "
            "density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from mu and sigma stated with them -- "
            "so a lognormal distribution with mu = 1, "
            "sigma = 0.5 gives mean exp(mu + "
            "sigma^2/2) = 3.080, not 1 (mu is the "
            "mean of ln X, not of X), median "
            "exp(mu) = 2.718, mode exp(mu - sigma^2) "
            "= 2.117, variance 2.695 and "
            "P(X <= 4.482) = Phi(1) = 0.8413. A bare "
            "Lognormal(a, b) pair is not parsed, "
            "because some texts give the mean and sd "
            "of X itself; conditional sentences are "
            "not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes exp(mu + sigma^2/2) or "
            "Phi((ln x - mu) / sigma), so wrong "
            "lognormal maths passes judging whenever "
            "its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
