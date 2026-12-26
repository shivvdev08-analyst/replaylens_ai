"""Normal-distribution audit: sigma is not the variance.

Normal claims swap the two tails and confuse sigma with
sigma^2: "normal with mu = 100 and sigma = 15, so
P(X > 130) = 0.977" passes judging whenever 0.977 is
grounded, even though 130 is z = (130 - 100) / 15 = 2
standard deviations above the mean, so only about
2.3% of the mass lies above it: P(X > 130) =
1 - Phi(2) = 0.0228, and 0.977 is P(X <= 130), the
wrong tail. The same family quotes variance = sigma
(15 instead of 225), standard deviation = variance,
an inverted z-score sigma / (x - mu), x / sigma with
the mean never subtracted, a density with the
sqrt(2 pi) dropped, and a non-zero P(X = x) for a
continuous variable, where any single point has
probability 0.

This audit extracts stated z-score, tail-probability,
variance, standard-deviation and density claims from
output steps and recomputes them from the mu and sigma
stated in the same sentence:

- ``wrong_z_score`` -- z = (x - mu) / sigma; the
  inverted sigma / (x - mu), x / sigma (mean never
  subtracted) and (x - mu) / sigma^2 are named traps.
- ``wrong_probability`` -- P(X <= x) = Phi(z) and
  P(X > x) = 1 - Phi(z); the swapped tail and
  P(X = x) quoted non-zero are named traps.
- ``wrong_variance`` -- sigma^2; sigma itself quoted
  as the variance is the named trap.
- ``wrong_standard_deviation`` -- sigma; sigma^2
  quoted as the sd is the named trap.
- ``wrong_density`` -- f(x) = exp(-z^2 / 2) /
  (sigma sqrt(2 pi)); dropping sqrt(2 pi) is named.
- ``invalid_configuration`` -- sigma <= 0, probability
  outside [0, 1], negative variance/sd.

Correct claims are counted too, so the error rate has
a denominator (``normal_error_rate`` is null when none
was stated). Honest scope: the sentence must say
"normal" and state mu and sigma (symbols or words)
with the claim; interval claims (between a and b),
empirical-rule percentages and approximations to other
distributions are not parsed. "About" widens tolerance
to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

NORMAL_KINDS = (
    "wrong_z_score",
    "wrong_probability",
    "wrong_variance",
    "wrong_standard_deviation",
    "wrong_density",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"\bbetween\b|empirical\s+rule|approximation|"
    r"68\s*%|95\s*%|99\.7\s*%", re.IGNORECASE)
_MU_RE = re.compile(
    r"(?:\bmu\b|μ|mean\s+mu)\s*(?:is|was|=|:)?\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
_SIGMA_RE = re.compile(
    r"(?:\bsigma\b|σ)\s*(?:is|was|=|:)?\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
_X_RE = re.compile(
    rf"(?-i:\bx\b)\s*=\s*(?P<value>{_NUM})")
_Z_RE = re.compile(
    r"\bz(?:-score|\s+score)?\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_Z_OF_RE = re.compile(
    rf"\bz(?:-score|\s+score)?\s+of\s+{_NUM}\s+"
    rf"(?:is|was|=|:)\s*{_APPROX}(?P<value>{_NUM})",
    re.IGNORECASE)
_TAIL_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>)\s*"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_TAIL_WORDS_RE = re.compile(
    r"probability\s+(?:that\s+)?X\s+is\s+"
    r"(?P<dir>below|less\s+than|under|above|"
    r"greater\s+than|over)\s+"
    rf"(?P<x>{_NUM})\b[^=]{{0,30}}?\b(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_POINT_PX_RE = re.compile(
    r"P\(\s*X\s*=\s*"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_VARIANCE_RE = re.compile(
    r"\bvariance\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_SD_RE = re.compile(
    r"(?:standard\s+deviation|(?-i:\bSD\b))\s*"
    r"(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_DENSITY_RE = re.compile(
    r"(?:density\s+at\s+(?:x\s*=\s*)?|(?-i:\bf\())"
    rf"(?P<x>{_NUM})\)?\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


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


def _sentence_claims(sentence: str) -> list[dict]:
    if "normal" not in sentence.lower():
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _MU_RE.search(sentence)
    sigma_match = _SIGMA_RE.search(sentence)
    if mu_match is None or sigma_match is None:
        return []
    tail_matches = (list(_TAIL_PX_RE.finditer(sentence))
                    + list(_TAIL_WORDS_RE.finditer(sentence)))
    point_matches = list(_POINT_PX_RE.finditer(sentence))
    z_match = _Z_RE.search(sentence) or _Z_OF_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    density_match = _DENSITY_RE.search(sentence)
    if (not tail_matches and not point_matches
            and z_match is None and variance_match is None
            and sd_match is None and density_match is None):
        return []
    mu = _num(mu_match.group("value"))
    sigma = _num(sigma_match.group("value"))
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    if sigma <= 0:
        results.append(_issue(
            "invalid_configuration", claim,
            f"a normal sigma of {_fmt(sigma)} is "
            "impossible: sigma is a standard deviation "
            "and must be positive"))
        return results
    variance = sigma * sigma

    if z_match is not None:
        x_match = _X_RE.search(sentence)
        if x_match is not None:
            x = _num(x_match.group("value"))
            z = (x - mu) / sigma
            _check(
                results, "wrong_z_score",
                f"the z-score of x = {_fmt(x)}",
                z_match.group("value"), z, claim, approx,
                f"z = (x - mu) / sigma = ({_fmt(x)} - "
                f"{_fmt(mu)}) / {_fmt(sigma)}",
                [(sigma / (x - mu) if x != mu else None,
                  "sigma / (x - mu), the z-score "
                  "inverted -- the distance from the "
                  "mean goes on top"),
                 (x / sigma if mu != 0 else None,
                  "x / sigma -- the mean was never "
                  "subtracted"),
                 ((x - mu) / variance if sigma != 1 else None,
                  "(x - mu) / sigma^2 -- z divides by "
                  "sigma, not by the variance")])
    for match in tail_matches:
        x = _num(match.group("x"))
        raw = match.group("value")
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        z = (x - mu) / sigma
        op = match.groupdict().get("op")
        if op is not None:
            upper = op in (">", ">=", "≥")
            label = f"P(X {op} {_fmt(x)})"
        else:
            upper = match.group("dir").lower() in (
                "above", "greater than", "over")
            label = (f"P(X {'>' if upper else '<'} "
                     f"{_fmt(x)})")
        expected = 1.0 - _phi(z) if upper else _phi(z)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)} "
                f"at z = {_fmt(z)})"))
            continue
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"z = ({_fmt(x)} - {_fmt(mu)}) / "
            f"{_fmt(sigma)} = {_fmt(z)}, Phi(z) = "
            f"{_fmt(_phi(z))}",
            [(1.0 - expected,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the two tails sum to 1"),
             (_phi(-abs(z)) if upper and z > 0 else None,
              "Phi(-z) quoted for the upper tail "
              "without checking the sign of z")],
            percent="%" in raw)
    for match in point_matches:
        x = _num(match.group("x"))
        raw = match.group("value")
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        z = (x - mu) / sigma
        density = (math.exp(-z * z / 2.0)
                   / (sigma * math.sqrt(2.0 * math.pi)))
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                "0 and 1, and P(X = x) is exactly 0 "
                "for a continuous normal variable"))
            continue
        _check(
            results, "wrong_probability",
            f"P(X = {_fmt(x)})", raw, 0.0, claim, approx,
            "a single point has no width, so its "
            "probability under a continuous normal "
            "curve is 0; only intervals have area",
            [(density,
              "the density f(x) quoted as a "
              "probability -- density is height, "
              "probability is area")],
            percent="%" in raw)
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here variance = sigma^2 = "
                f"{_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                f"a normal variance is sigma^2 = "
                f"{_fmt(sigma)}^2",
                [(sigma if sigma != 1 else None,
                  "sigma itself quoted as the variance "
                  "-- sigma is the standard deviation; "
                  "the variance is sigma squared")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is sigma = {_fmt(sigma)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sigma,
                claim, approx,
                f"the sd of a normal is sigma itself",
                [(variance if sigma != 1 else None,
                  "sigma^2, the variance, quoted as "
                  "the standard deviation -- the sd "
                  "is its square root, sigma")])
    if density_match is not None:
        x = _num(density_match.group("x"))
        z = (x - mu) / sigma
        expected = (math.exp(-z * z / 2.0)
                    / (sigma * math.sqrt(2.0 * math.pi)))
        _check(
            results, "wrong_density",
            f"the density at x = {_fmt(x)}",
            density_match.group("value"), expected,
            claim, approx,
            f"f(x) = exp(-z^2 / 2) / (sigma sqrt(2 pi)) "
            f"with z = {_fmt(z)}",
            [(math.exp(-z * z / 2.0) / sigma,
              "exp(-z^2 / 2) / sigma with the "
              "sqrt(2 pi) dropped -- without it the "
              "curve does not integrate to 1")])
    return results


def extract_normal(content: str) -> list[dict]:
    """Stated normal z/tail/variance/sd/density claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step normal-distribution issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_normal(step.content)
        results.append({
            "step": step,
            "normal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def normal(traces, *,
           agent_name: str | None = None,
           tag: str | None = None,
           limit: int = 10) -> dict:
    """Audit output steps for wrong normal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in NORMAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "normal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["normal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["normal_claims_checked"] += checked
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
                "normal_claims_checked": checked,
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
        checked = agent["normal_claims_checked"]
        by_agent.append({
            **agent, "normal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["normal_error_rate"] is None,
        -(a["normal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_normal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_normal_claims": steps_with_claims,
        "normal_claims_checked": claims_checked,
        "normal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "normal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated normal z-score, tail-probability, "
            "variance, standard-deviation and density "
            "claims in output steps are recomputed "
            "from the mu and sigma stated with them "
            "-- so mu = 100, sigma = 15 gives "
            "z = (130 - 100) / 15 = 2 for x = 130, "
            "P(X > 130) = 1 - Phi(2) = 0.0228, not "
            "0.977 (that is the wrong tail), "
            "variance = sigma^2 = 225, not 15, and "
            "P(X = 130) = 0 for a continuous "
            "variable. Interval and empirical-rule "
            "sentences are not parsed. The judge "
            "checks that numbers appear in evidence, "
            "never recomputes Phi(z), so wrong "
            "normal maths passes judging whenever "
            "its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
