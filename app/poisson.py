"""Poisson audit: the factorial is not optional.

Poisson claims drop pieces of P(X = k) = e^-lambda *
lambda^k / k!: "Poisson with lambda = 3, so P(X = 2)
= 0.448" passes judging whenever 0.448 is grounded,
even though 0.448 is e^-3 * 3^2 with the 2! forgotten.
The true value is e^-3 * 9/2 = 0.224. The same family
of slips quotes P(X = 0) = e^-lambda for any k, gives
variance = lambda^2 (it equals lambda, like the mean)
and standard deviation = lambda (it is sqrt(lambda)).

This audit extracts stated Poisson probability, mean,
variance and standard-deviation claims from output
steps and recomputes them from the lambda stated in
the same sentence:

- ``wrong_probability`` -- e^-lambda * lambda^k / k!;
  dropping k!, dropping e^-lambda and quoting
  P(X = 0) for k > 0 are named traps.
- ``wrong_mean`` -- the mean is lambda; sqrt(lambda)
  (the standard deviation) quoted as the mean is a
  named trap.
- ``wrong_variance`` -- the variance is lambda too;
  lambda^2 and sqrt(lambda) are named traps.
- ``wrong_standard_deviation`` -- sqrt(lambda);
  lambda itself quoted as the sd is a named trap.
- ``invalid_configuration`` -- lambda not positive,
  probability outside [0, 1], negative variance/sd.

Correct claims are counted too, so the error rate has
a denominator (``poisson_error_rate`` is null when
none was stated). Honest scope: the sentence must say
"Poisson" and state lambda with the claim; cumulative
claims (at most / at least / P(X <= k)), binomial and
normal approximations are not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

POISSON_KINDS = (
    "wrong_probability",
    "wrong_mean",
    "wrong_variance",
    "wrong_standard_deviation",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"at\s+most|at\s+least|cumulative|binomial|"
    r"normal\s+approximation|≤|≥|P\(\s*X\s*[<>]",
    re.IGNORECASE)
_LAMBDA_RE = re.compile(
    r"(?:lambda|λ)\s*(?:is|was|=|:)?\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
_PROB_PX_RE = re.compile(
    r"P\(\s*X\s*=\s*(?P<k>\d+)\s*\)\s*"
    r"(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_PROB_EXACTLY_RE = re.compile(
    r"probability\s+of\s+exactly\s+(?P<k>\d+)\b"
    r"[^=]{0,40}?\b(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_MEAN_RE = re.compile(
    r"\bmean(?!\s+rate)\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_VARIANCE_RE = re.compile(
    r"\bvariance\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_SD_RE = re.compile(
    r"(?:standard\s+deviation|(?-i:\bSD\b))\s*"
    r"(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _pmf(lam, k):
    # Log form stays finite for large lambda/k.
    return math.exp(-lam + k * math.log(lam)
                    - math.lgamma(k + 1))


def _check(results, kind, label, raw, expected, claim,
           approx, workings, traps, percent=False):
    claimed = _num(raw.replace("%", "").strip())
    if percent:
        claimed /= 100.0
    tolerance = _tolerance(
        raw.replace("%", "").strip(), 1.0, expected, approx)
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
    if "poisson" not in sentence.lower():
        return []
    if _SKIP_RE.search(sentence):
        return []
    lambda_match = _LAMBDA_RE.search(sentence)
    if lambda_match is None:
        return []
    prob_matches = (list(_PROB_PX_RE.finditer(sentence))
                    + list(_PROB_EXACTLY_RE.finditer(sentence)))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    if (not prob_matches and mean_match is None
            and variance_match is None and sd_match is None):
        return []
    lam = _num(lambda_match.group("value"))
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    if lam <= 0:
        results.append(_issue(
            "invalid_configuration", claim,
            f"a Poisson lambda of {_fmt(lam)} is "
            "impossible: lambda is a mean count and "
            "must be positive"))
        return results
    sd = math.sqrt(lam)

    for match in prob_matches:
        k = int(match.group("k"))
        raw = match.group("value")
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _pmf(lam, k)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 (P(X = {k}) = e^-{_fmt(lam)} * "
                f"{_fmt(lam)}^{k} / {k}! = "
                f"{_fmt(expected)})"))
            continue
        _check(
            results, "wrong_probability",
            f"P(X = {k})", raw, expected, claim, approx,
            f"P(X = k) = e^-lambda * lambda^k / k! with "
            f"lambda = {_fmt(lam)}, k = {k}",
            [(math.exp(-lam) * lam ** k if k <= 100 else None,
              "e^-lambda * lambda^k with the k! "
              "denominator dropped -- divide by k!"),
             (lam ** k / math.factorial(k) if k <= 100 else None,
              "lambda^k / k! with the e^-lambda factor "
              "dropped"),
             (math.exp(-lam) if k else None,
              "P(X = 0) = e^-lambda quoted for this k "
              "-- the lambda^k / k! factor is missing")],
            percent="%" in raw)
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), lam, claim, approx,
            f"a Poisson mean equals lambda = {_fmt(lam)}",
            [(sd,
              "sqrt(lambda), the standard deviation, "
              "quoted as the mean")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here variance = lambda = "
                f"{_fmt(lam)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, lam, claim, approx,
                f"a Poisson variance equals lambda = "
                f"{_fmt(lam)}, the same as the mean",
                [(lam * lam,
                  "lambda^2 -- the Poisson variance is "
                  "lambda itself, not its square"),
                 (sd,
                  "sqrt(lambda), the standard deviation, "
                  "quoted as the variance")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it is "
                f"sqrt(lambda) = {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd, claim,
                approx,
                f"sd = sqrt(variance) = sqrt(lambda) = "
                f"sqrt({_fmt(lam)})",
                [(lam,
                  "lambda itself -- that is the mean and "
                  "variance; the sd is sqrt(lambda)")])
    return results


def extract_poisson(content: str) -> list[dict]:
    """Stated Poisson probabilities/means/variances/sds."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step Poisson issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_poisson(step.content)
        results.append({
            "step": step,
            "poisson_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def poisson(traces, *,
            agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong Poisson maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in POISSON_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "poisson_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["poisson_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["poisson_claims_checked"] += checked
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
                "poisson_claims_checked": checked,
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
        checked = agent["poisson_claims_checked"]
        by_agent.append({
            **agent, "poisson_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["poisson_error_rate"] is None,
        -(a["poisson_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_poisson_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_poisson_claims": steps_with_claims,
        "poisson_claims_checked": claims_checked,
        "poisson_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "poisson_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Poisson probability, mean, variance "
            "and standard-deviation claims in output "
            "steps are recomputed from the lambda stated "
            "with them -- so lambda = 3 gives P(X = 2) = "
            "e^-3 * 9/2 = 0.224, not 0.448 (that drops "
            "the 2!), mean = variance = 3 and sd = "
            "sqrt(3) = 1.732, not variance = 9. "
            "Cumulative, binomial and normal-"
            "approximation sentences are not parsed. "
            "The judge checks that numbers appear in "
            "evidence, never recomputes the pmf, so "
            "wrong Poisson maths passes judging whenever "
            "its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
