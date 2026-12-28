"""Logistic-distribution audit: variance pi^2 s^2/3.

A logistic variable with location mu and scale s
has CDF sigmoid((x - mu) / s) -- the same sigmoid
as logistic regression, but here it is a
distribution over x, not a classifier. "Logistic
distribution with location mu = 0, scale s = 1, so
the variance is 1" passes judging whenever 1 is
grounded, even though the variance is
pi^2 s^2 / 3 = 3.2899 (not s^2), the sd is
pi s / sqrt(3) = 1.8138 (not s; s is only the
scale), mean = median = mode = mu = 0,
P(X <= 1) = sigmoid(1) = 0.7311 (not the normal
Phi((1 - 0) / 1) = 0.8413; the logistic tails are
heavier than the normal's), f(0) = 1 / (4s) = 0.25,
and quoting that density as P(X = 0) confuses a
density with a point probability (always 0).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from mu and s
stated in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(s <= 0, probability outside [0, 1], negative
variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "logistic distribution"/"logistic-distributed"
(etc.) and state location plus scale with the
claim -- a bare Logistic(a, b) pair is not parsed,
because parameter order varies between texts;
"logistic regression" sentences are not parsed
(that is a classifier, not this distribution), and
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

LOGISTIC_DISTRIBUTION_KINDS = (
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
    r"logistic\s+regression|given\s+that|conditional",
    re.IGNORECASE)
_NAME_RE = re.compile(
    r"logistic[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_MU_RES = (
    re.compile(
        rf"location\s*(?:mu|μ)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_S_RES = (
    re.compile(
        rf"scale\s*(?:s)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"\bs\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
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


def _cdf(x, mu, s):
    z = (x - mu) / s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def _density(x, mu, s):
    exp_neg_abs_z = math.exp(-abs((x - mu) / s))
    return exp_neg_abs_z / (s * (1.0 + exp_neg_abs_z) ** 2)


def _variance(s):
    return math.pi ** 2 * s * s / 3.0


def _sd(s):
    return math.pi * s / math.sqrt(3.0)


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
    s_match = _first(_S_RES, sentence)
    if mu_match is None or s_match is None:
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
    s = _num(s_match.group("value"))
    if s <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"mu = {_fmt(mu)}, s = {_fmt(s)} "
            "is impossible: s is the scale "
            "and must be positive")]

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
            expected = _cdf(x, mu, s)
        else:
            expected = 1.0 - _cdf(x, mu, s)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        density = _density(x, mu, s)
        normal_trap = _phi((x - mu) / s)
        if op in (">", ">=", "≥"):
            normal_trap = 1.0 - normal_trap
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"logistic distribution with mu = "
            f"{_fmt(mu)}, s = {_fmt(s)}: "
            "P(X <= x) = sigmoid((x - mu) / s) = "
            "1 / (1 + exp(-(x - mu) / s))",
            [(density if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (normal_trap if op != "=" else None,
              "the normal answer Phi((x - mu) / "
              "s) -- s is not an sd (the sd is "
              "pi s / sqrt(3)); the logistic CDF is "
              "the sigmoid of (x - mu) / s, with "
              "heavier tails than the normal"),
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
                f"{_fmt(_density(x, mu, s))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, mu, s), claim, approx,
            "a logistic density is "
            "exp(-z) / (s (1 + exp(-z))^2) with "
            "z = (x - mu) / s, peaking at "
            "1 / (4s) at x = mu",
            [(_cdf(x, mu, s),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (math.exp(-0.5 * ((x - mu) / s) ** 2)
              / (s * math.sqrt(2.0 * math.pi)),
              "the normal density quoted as the "
              "logistic density -- the logistic peak "
              "is 1 / (4s) and its tails fall like "
              "exp(-|x| / s), not exp(-x^2)")])
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), mu, claim,
            approx,
            "a logistic mean is the location mu: "
            "the density is symmetric about mu",
            [(s if s != mu else None,
              "s quoted as the mean -- s is the scale; "
              "the mean is mu")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here it is pi^2 s^2 / 3 = "
                f"{_fmt(_variance(s))})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, _variance(s), claim, approx,
                "a logistic variance is pi^2 s^2 / 3, "
                "about 3.2899 s^2",
                [(s * s,
                  "s^2 quoted as the variance -- s is "
                  "only the scale; the variance is "
                  "pi^2 s^2 / 3"),
                 (_sd(s),
                  "the sd pi s / sqrt(3) quoted as the "
                  "variance -- square it to get "
                  "pi^2 s^2 / 3")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "standard deviations are never "
                f"negative (here it is pi s / sqrt(3) = "
                f"{_fmt(_sd(s))})"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation",
                raw, _sd(s), claim, approx,
                "a logistic sd is pi s / sqrt(3), "
                "about 1.8138 s, the square root of "
                "the variance pi^2 s^2 / 3",
                [(s,
                  "s quoted as the sd -- s is only the "
                  "scale; the sd is pi s / sqrt(3)"),
                 (_variance(s),
                  "the variance pi^2 s^2 / 3 quoted as "
                  "the sd -- take its square root, "
                  "pi s / sqrt(3)")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), mu, claim,
            approx,
            "a logistic median is the location mu: "
            "half the mass lies on each side, "
            "P(X <= mu) = sigmoid(0) = 0.5",
            [(s if s != mu else None,
              "s quoted as the median -- s is the "
              "scale; the median is mu"),
             (mu + s * math.log(3.0),
              "mu + s ln 3 quoted as the median -- "
              "that is the third quartile (75% lies "
              "below it, sigmoid(ln 3) = 0.75); "
              "the median is mu"),
             (mu - s * math.log(3.0),
              "mu - s ln 3 quoted as the median -- "
              "that is the first quartile (25% lies "
              "below it); the median is mu")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), mu, claim,
            approx,
            "a logistic density peaks at the location "
            "mu, where f(mu) = 1 / (4s)",
            [(s if s != mu else None,
              "s quoted as the mode -- s is the "
              "scale; the density peaks at mu")])
    return results


def extract_logistic_distribution(content: str) -> list[dict]:
    """Stated logistic-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_logistic_distribution(step.content)
        results.append({
            "step": step,
            "logistic_distribution_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def logistic_distribution(traces, *,
                          agent_name: str | None = None,
                          tag: str | None = None,
                          limit: int = 10) -> dict:
    """Audit output steps for wrong logistic maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in LOGISTIC_DISTRIBUTION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "logistic_distribution_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "logistic_distribution_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["logistic_distribution_claims_checked"] \
                    += checked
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
                "logistic_distribution_claims_checked": checked,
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
        checked = agent["logistic_distribution_claims_checked"]
        by_agent.append({
            **agent, "logistic_distribution_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["logistic_distribution_error_rate"] is None,
        -(a["logistic_distribution_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_logistic_distribution_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_logistic_distribution_claims":
            steps_with_claims,
        "logistic_distribution_claims_checked": claims_checked,
        "logistic_distribution_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "logistic_distribution_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated logistic-distribution "
            "tail/point-probability, density, mean, "
            "variance, standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from mu and s stated with "
            "them -- so a logistic distribution with "
            "mu = 0, s = 1 has mean, median and mode "
            "mu = 0, variance pi^2 s^2 / 3 = 3.2899, "
            "sd pi s / sqrt(3) = 1.8138, "
            "P(X <= 1) = sigmoid(1) = 0.7311 and "
            "f(0) = 1 / (4s) = 0.25, not variance "
            "s^2 = 1, sd s = 1, or the normal "
            "Phi(1) = 0.8413 (s is only the scale). "
            "A bare Logistic(a, b) pair is not "
            "parsed, because parameter order varies "
            "between texts; \"logistic regression\" "
            "sentences (a classifier, not this "
            "distribution) and conditional sentences "
            "are not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes sigmoid((x - mu) / s) or "
            "pi^2 s^2 / 3, so wrong logistic maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a "
            "worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when none "
            "was stated."),
    }
