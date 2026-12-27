"""Gumbel audit: the mean is mu + gamma*beta, not mu.

A Gumbel (extreme-value) variable with location mu
and scale beta has CDF exp(-exp(-(x - mu) / beta))
and density (1 / beta) exp(-(z + exp(-z))) with
z = (x - mu) / beta -- the distribution of maxima,
right-skewed, so its centre measures split apart:
mode = mu, median = mu - beta ln(ln 2)
= mu + 0.3665 beta, mean = mu + gamma beta
(gamma = 0.5772, Euler-Mascheroni), variance
= pi^2 beta^2 / 6, sd = pi beta / sqrt(6).
"Gumbel distribution with location mu = 2, scale
beta = 3, so the mean is 2" passes judging whenever
2 is grounded, even though 2 is the mode: the mean
is 3.7316, the median 3.0995, the variance 14.8044
(not beta^2 = 9), the sd 3.8476 (not beta = 3),
P(X <= 5) = exp(-exp(-1)) = 0.6922 (not the normal
Phi((5 - 2) / 3) = 0.8413, and P(X <= mu) is
exp(-1) = 0.3679, not 0.5), and quoting the density
f(2) = exp(-1) / beta = 0.1226 as P(X = 2) confuses
a density with a point probability (always 0).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from mu and
beta stated in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(beta <= 0, probability outside [0, 1], negative
variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "gumbel distribution"/"gumbel-distributed"
(etc.) and state location plus scale with the
claim -- a bare Gumbel(a, beta) pair is not parsed,
because some texts give the scale first, and the
minimum (reverse) Gumbel is not distinguished;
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

GUMBEL_KINDS = (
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
    r"gumbel[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_MU_RES = (
    re.compile(
        rf"location\s*(?:mu|μ)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_BETA_RES = (
    re.compile(
        rf"scale\s*(?:beta|β)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bbeta\b|β)\s*(?:is|=|:)\s*"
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


_EULER_GAMMA = 0.5772156649015329


def _cdf(x, mu, beta):
    z = (x - mu) / beta
    if z < -700:  # exp(-z) overflows; CDF is 0
        return 0.0
    return math.exp(-math.exp(-z))


def _density(x, mu, beta):
    z = (x - mu) / beta
    if z < -700:
        return 0.0
    return math.exp(-(z + math.exp(-z))) / beta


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
    beta_match = _first(_BETA_RES, sentence)
    if mu_match is None or beta_match is None:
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
    beta = _num(beta_match.group("value"))
    if beta <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"mu = {_fmt(mu)}, beta = {_fmt(beta)} "
            "is impossible: beta is the scale "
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
            expected = _cdf(x, mu, beta)
        else:
            expected = 1.0 - _cdf(x, mu, beta)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        density = _density(x, mu, beta)
        normal_trap = _phi((x - mu) / beta)
        if op in (">", ">=", "≥"):
            normal_trap = 1.0 - normal_trap
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"Gumbel distribution with mu = "
            f"{_fmt(mu)}, beta = {_fmt(beta)}: "
            "P(X <= x) = exp(-exp(-(x - mu) / beta)), "
            "so P(X <= mu) = exp(-1) = 0.3679, "
            "not 0.5",
            [(density if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (normal_trap if op != "=" else None,
              "the normal answer Phi((x - mu) / "
              "beta) -- beta is not an sd (the sd "
              "is pi*beta/sqrt(6)); the Gumbel CDF "
              "is the double exponential "
              "exp(-exp(-z)), right-skewed, not "
              "the symmetric normal"),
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
                f"{_fmt(_density(x, mu, beta))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, mu, beta), claim, approx,
            "a Gumbel density is "
            "(1 / beta) exp(-(z + exp(-z))) with "
            "z = (x - mu) / beta, peaking at "
            "exp(-1) / beta at x = mu",
            [(_cdf(x, mu, beta),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (math.exp(-0.5 * ((x - mu) / beta) ** 2)
              / (beta * math.sqrt(2.0 * math.pi)),
              "the normal density quoted as the "
              "Gumbel density -- the Gumbel peak "
              "is exp(-1) / beta at the mode mu, "
              "with a long right tail, not the "
              "symmetric normal bell")])
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"),
            mu + _EULER_GAMMA * beta, claim, approx,
            "a Gumbel mean is mu + gamma*beta "
            "(gamma = 0.5772, Euler-Mascheroni): "
            "the right-skewed maximum distribution "
            "pulls the mean above the mode mu",
            [(mu,
              "mu quoted as the mean -- mu is the "
              "mode; the mean is mu + gamma*beta, "
              "shifted right by the skew"),
             (mu - beta * math.log(math.log(2.0)),
              "the median mu + 0.3665 beta quoted "
              "as the mean -- mode < median < mean "
              "for this right-skewed distribution"),
             (beta if beta != mu + _EULER_GAMMA * beta
              else None,
              "beta quoted as the mean -- beta is "
              "the scale; the mean is "
              "mu + gamma*beta")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                "negative (here it is "
                "pi^2 beta^2 / 6 = "
                f"{_fmt(math.pi ** 2 * beta * beta / 6.0)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, math.pi ** 2 * beta * beta / 6.0,
                claim, approx,
                "a Gumbel variance is pi^2 beta^2 / 6",
                [(beta * beta,
                  "beta^2 quoted as the variance -- "
                  "the factor is pi^2 / 6 = 1.6449, "
                  "not 1"),
                 (math.pi * beta / math.sqrt(6.0),
                  "the sd pi*beta/sqrt(6) quoted as "
                  "the variance -- square it to get "
                  "pi^2 beta^2 / 6")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "standard deviations are never "
                "negative (here it is "
                "pi*beta/sqrt(6) = "
                f"{_fmt(math.pi * beta / math.sqrt(6.0))})"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation",
                raw, math.pi * beta / math.sqrt(6.0),
                claim, approx,
                "a Gumbel sd is pi*beta/sqrt(6), the "
                "square root of the variance "
                "pi^2 beta^2 / 6",
                [(beta,
                  "beta quoted as the sd -- beta is "
                  "the scale; the sd is "
                  "pi*beta/sqrt(6) = 1.2825 beta"),
                 (math.pi ** 2 * beta * beta / 6.0,
                  "the variance pi^2 beta^2 / 6 "
                  "quoted as the sd -- take its "
                  "square root, pi*beta/sqrt(6)")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"),
            mu - beta * math.log(math.log(2.0)),
            claim, approx,
            "a Gumbel median is mu - beta ln(ln 2) "
            "= mu + 0.3665 beta: P(X <= mu) = "
            "exp(-1) = 0.3679, so the median sits "
            "right of the mode",
            [(mu,
              "mu quoted as the median -- mu is "
              "the mode, with only 36.79% of mass "
              "below it; the median is "
              "mu + 0.3665 beta"),
             (mu + _EULER_GAMMA * beta,
              "the mean mu + gamma*beta quoted as "
              "the median -- mode < median < mean "
              "for this right-skewed distribution")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), mu, claim,
            approx,
            "a Gumbel density peaks at the location "
            "mu, where f(mu) = exp(-1) / beta",
            [(mu + _EULER_GAMMA * beta,
              "the mean mu + gamma*beta quoted as "
              "the mode -- the density peaks at "
              "mu; the skew pulls the mean right "
              "of the peak"),
             (beta if beta != mu else None,
              "beta quoted as the mode -- beta is "
              "the scale; the density peaks at mu")])
    return results


def extract_gumbel(content: str) -> list[dict]:
    """Stated Gumbel-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_gumbel(step.content)
        results.append({
            "step": step,
            "gumbel_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def gumbel(traces, *,
            agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong Gumbel maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in GUMBEL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "gumbel_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["gumbel_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["gumbel_claims_checked"] += checked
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
                "gumbel_claims_checked": checked,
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
        checked = agent["gumbel_claims_checked"]
        by_agent.append({
            **agent, "gumbel_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["gumbel_error_rate"] is None,
        -(a["gumbel_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_gumbel_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_gumbel_claims": steps_with_claims,
        "gumbel_claims_checked": claims_checked,
        "gumbel_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "gumbel_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Gumbel tail/point-probability, "
            "density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from mu and beta stated with them -- "
            "so a Gumbel distribution with mu = 2, "
            "beta = 3 has mode mu = 2, median "
            "mu + 0.3665 beta = 3.0995, mean "
            "mu + gamma*beta = 3.7316, variance "
            "pi^2 beta^2 / 6 = 14.8044, sd "
            "pi*beta/sqrt(6) = 3.8476, "
            "P(X <= 5) = 0.6922 and f(2) = 0.1226, "
            "not mean mu = 2 (that is the mode) "
            "or variance beta^2 = 9. A bare "
            "Gumbel(a, b) pair is not parsed, "
            "because some texts give the scale "
            "first, and the minimum (reverse) "
            "Gumbel is not distinguished; "
            "conditional sentences are not parsed. "
            "The judge checks that numbers appear "
            "in evidence, never recomputes "
            "exp(-exp(-(x - mu) / beta)) or "
            "mu + gamma*beta, so wrong Gumbel "
            "maths passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims "
            "are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
