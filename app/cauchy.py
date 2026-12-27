"""Cauchy audit: the mean does not exist.

A Cauchy variable with location x0 and scale gamma
has density gamma / (pi ((x - x0)^2 + gamma^2)) --
tails so heavy (falling like 1/x^2) that the mean
integral never converges: "Cauchy distribution with
location x0 = 2, scale gamma = 3, so the mean is 2"
passes judging whenever 2 is grounded, even though
the mean is undefined (not x0 -- x0 is the median
and the mode), the variance and sd are likewise
undefined (not gamma^2 = 9 and gamma = 3; gamma is
the half-width at half maximum, and the IQR is
2 gamma), P(X <= 5) = 0.5 + arctan((5 - 2) / 3) / pi
= 0.75 (not the normal Phi((5 - 2) / 3) = 0.8413),
and quoting the density f(2) = 1 / (3 pi) = 0.1061
as P(X = 2) confuses a density with a point
probability (always 0). Sample means of Cauchy
draws never settle -- the law of large numbers
needs a finite mean.

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from x0 and
gamma stated in the same sentence. A stated
"mean/variance/sd is undefined" (or "does not
exist"; "infinite" for variance/sd) counts as a
correct claim; any numeric mean/variance/sd is
wrong by construction.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(gamma <= 0, probability outside [0, 1], negative
density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "cauchy distribution"/"cauchy-distributed"
(etc.) and state location plus scale with the
claim -- a bare Cauchy(a, b) pair is not parsed,
because some texts give the scale first;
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

CAUCHY_KINDS = (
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
    r"cauchy[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_X0_RES = (
    re.compile(
        rf"location\s*(?:x_?0)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"\bx_?0\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_GAMMA_RES = (
    re.compile(
        rf"(?:scale|half-?width(?:\s+at\s+half\s+"
        rf"(?:maximum|max))?)\s*(?:gamma|γ)?\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"(?:\bgamma\b|γ)\s*(?:is|=|:)\s*"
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
_UNDEFINED_RE = re.compile(
    r"\b(?P<what>mean|variance|standard\s+deviation)"
    r"\s+(?:is\s+)?(?P<word>undefined|infinite|"
    r"does\s+not\s+exist|doesn't\s+exist)",
    re.IGNORECASE)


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


def _cdf(x, x0, gamma):
    return 0.5 + math.atan((x - x0) / gamma) / math.pi


def _density(x, x0, gamma):
    return gamma / (math.pi * ((x - x0) ** 2 + gamma ** 2))


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    x0_match = _first(_X0_RES, sentence)
    gamma_match = _first(_GAMMA_RES, sentence)
    if x0_match is None or gamma_match is None:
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
    undefined_matches = list(
        _UNDEFINED_RE.finditer(sentence))
    if (not px_matches and not density_matches
            and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None
            and not undefined_matches):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    x0 = _num(x0_match.group("value"))
    gamma = _num(gamma_match.group("value"))
    if gamma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"x0 = {_fmt(x0)}, gamma = {_fmt(gamma)} "
            "is impossible: gamma is the scale "
            "(half-width at half maximum) and must "
            "be positive")]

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
            expected = _cdf(x, x0, gamma)
        else:
            expected = 1.0 - _cdf(x, x0, gamma)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        density = _density(x, x0, gamma)
        normal_trap = _phi((x - x0) / gamma)
        if op in (">", ">=", "≥"):
            normal_trap = 1.0 - normal_trap
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"Cauchy distribution with x0 = "
            f"{_fmt(x0)}, gamma = {_fmt(gamma)}: "
            "P(X <= x) = 0.5 + arctan((x - x0) / "
            "gamma) / pi",
            [(density if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (normal_trap if op != "=" else None,
              "the normal answer Phi((x - x0) / "
              "gamma) -- gamma is not an sd (the sd "
              "does not exist); the Cauchy CDF is "
              "0.5 + arctan((x - x0) / gamma) / pi, "
              "with much heavier tails"),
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
                f"{_fmt(_density(x, x0, gamma))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, x0, gamma), claim, approx,
            "a Cauchy density is gamma / (pi ((x - "
            "x0)^2 + gamma^2)), peaking at "
            "1 / (pi gamma) at x = x0",
            [(_cdf(x, x0, gamma),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (math.exp(-0.5 * ((x - x0) / gamma) ** 2)
              / (gamma * math.sqrt(2.0 * math.pi)),
              "the normal density quoted as the "
              "Cauchy density -- the Cauchy peak is "
              "1 / (pi gamma) and its tails fall like "
              "1/x^2, not exp(-x^2)")])
    # Numeric mean/variance/sd: wrong by construction --
    # none of them exists for a Cauchy variable.
    if mean_match is not None:
        claimed = _num(mean_match.group("value"))
        detail = (
            f"the mean is undefined, not "
            f"{_fmt(claimed)} (the Cauchy tails fall "
            "like 1/x^2, so the mean integral never "
            "converges -- sample means never settle)")
        if claimed == x0:
            detail += (
                "; that is x0, the location, quoted "
                "as the mean -- x0 is the median and "
                "the mode, not a mean")
        results.append(_issue("wrong_mean", claim, detail))
    if variance_match is not None:
        claimed = _num(variance_match.group("value"))
        detail = (
            f"the variance is undefined, not "
            f"{_fmt(claimed)} (the second moment "
            "diverges with the 1/x^2 tails)")
        if claimed == gamma ** 2:
            detail += (
                "; that is gamma^2 quoted as the "
                "variance -- gamma is the half-width "
                "at half maximum (IQR = 2 gamma), "
                "not an sd to square")
        results.append(_issue(
            "wrong_variance", claim, detail))
    if sd_match is not None:
        claimed = _num(sd_match.group("value"))
        detail = (
            f"the standard deviation is undefined, "
            f"not {_fmt(claimed)} (there is no "
            "variance to take the square root of)")
        if claimed == gamma:
            detail += (
                "; that is gamma quoted as the sd -- "
                "gamma is the half-width at half "
                "maximum, a scale, not a standard "
                "deviation")
        results.append(_issue(
            "wrong_standard_deviation", claim, detail))
    for m in undefined_matches:
        what = " ".join(m.group("what").lower().split())
        word = " ".join(m.group("word").lower().split())
        if what == "mean" and word == "infinite":
            results.append(_issue(
                "wrong_mean", claim,
                "the mean is undefined, not infinite "
                "(both tails diverge, so the integral "
                "has no value at all -- it does not "
                "run off to +infinity)"))
        else:
            results.append({"kind": None, "claim": claim})
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), x0, claim,
            approx,
            "a Cauchy median is the location x0: "
            "half the mass lies on each side, "
            "P(X <= x0) = 0.5",
            [(gamma if gamma != x0 else None,
              "gamma quoted as the median -- gamma "
              "is the scale (half-width at half "
              "maximum); the median is x0"),
             (x0 + gamma,
              "x0 + gamma quoted as the median -- "
              "that is the third quartile (75% lies "
              "below it); the median is x0")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), x0, claim,
            approx,
            "a Cauchy density peaks at the location "
            "x0, where f(x0) = 1 / (pi gamma)",
            [(gamma if gamma != x0 else None,
              "gamma quoted as the mode -- gamma is "
              "the scale; the density peaks at x0")])
    return results


def extract_cauchy(content: str) -> list[dict]:
    """Stated Cauchy-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_cauchy(step.content)
        results.append({
            "step": step,
            "cauchy_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def cauchy(traces, *,
           agent_name: str | None = None,
           tag: str | None = None,
           limit: int = 10) -> dict:
    """Audit output steps for wrong Cauchy maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in CAUCHY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "cauchy_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["cauchy_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["cauchy_claims_checked"] += checked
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
                "cauchy_claims_checked": checked,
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
        checked = agent["cauchy_claims_checked"]
        by_agent.append({
            **agent, "cauchy_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["cauchy_error_rate"] is None,
        -(a["cauchy_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_cauchy_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_cauchy_claims": steps_with_claims,
        "cauchy_claims_checked": claims_checked,
        "cauchy_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "cauchy_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Cauchy tail/point-probability, "
            "density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from x0 and gamma stated with them -- "
            "so a Cauchy distribution with x0 = 2, "
            "gamma = 3 has median and mode x0 = 2, "
            "P(X <= 5) = 0.75 and f(2) = 0.1061, "
            "while its mean, variance and sd are "
            "undefined (the 1/x^2 tails make the "
            "mean integral diverge), not 2, 9 and "
            "3. A bare Cauchy(a, b) pair is not "
            "parsed, because some texts give the "
            "scale first; conditional sentences are "
            "not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes 0.5 + arctan((x - x0) / "
            "gamma) / pi or whether a mean exists, "
            "so wrong Cauchy maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
