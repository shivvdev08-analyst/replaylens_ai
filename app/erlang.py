"""Erlang audit: sum of k exponential stages.

An Erlang variable is the waiting time
for k events in a Poisson process with
rate lambda: the sum of k independent
exponential(lambda) stages. Shape k is a
positive integer, rate lambda > 0, and
support is x >= 0. The mean is k/lambda
-- k = 4, lambda = 2 gives 2, not the
single-stage exponential mean 1/lambda
= 0.5 -- the variance is k/lambda^2 = 1
(not 1/lambda^2 = 0.25, not E[X^2] = 5),
sd sqrt(k)/lambda = 1, mode
(k - 1)/lambda = 1.5 (0 only when k = 1,
the exponential special case), median
about 1.836 (below the mean: right
skew). The CDF is the Poisson link
P(X <= x) = P(N >= k) for
N ~ Poisson(lambda x), i.e.
1 - e^(-lambda x) * sum_{n<k} (lambda x)^n/n!,
so P(X <= 2) = 0.5665 at k = 4,
lambda = 2, not the single-stage
1 - e^(-4) = 0.9817. It is continuous,
so P(X = x) = 0 for every x; the density
is not a point probability.
"Erlang distribution with k = 4 and
lambda = 2, so the mean is 0.5" passes
judging whenever 0.5 is grounded.

This audit extracts stated tail/point-
probability, mean, variance, standard-
deviation, median and mode claims and
recomputes them from k and lambda (or
"rate") stated in the same sentence.
Kinds: wrong_probability, wrong_mean,
wrong_variance, wrong_standard_deviation,
wrong_median, wrong_mode,
invalid_configuration (non-integer or
non-positive k, lambda <= 0, probability
outside [0, 1], negative variance/sd/
median/mode -- support starts at 0).
Correct claims are counted, so the rate
is null when none stated. Honest scope:
sentence must say "Erlang distribution"
(or variable/distributed) and state both
k and lambda/rate with the claim -- a
bare Erlang(4, 2) is not parsed, the
scale (theta = 1/lambda) parametrisation
is not parsed (sentences mentioning
scale are skipped rather than risk
reading theta as lambda), conditional
sentences are not parsed, and density
claims are not checked. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

ERLANG_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_median", "wrong_mode",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional|\bscale\b|\btheta\b",
    re.IGNORECASE)
_NAME_RE = re.compile(
    r"\berlang[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_K_RE = re.compile(
    rf"\bk\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_LAMBDA_RE = re.compile(
    rf"(?:\blambda\b|λ|\brate\b)\s*(?:is|=|:)\s*"
    rf"(?P<value>{_NUM})",
    re.IGNORECASE)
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


def _cdf(x: float, k: int, lam: float) -> float:
    """P(X <= x) = 1 - P(Poisson(lam x) <= k - 1)."""
    if x <= 0:
        return 0.0
    t = lam * x
    # Log-sum-exp over the Poisson terms so a
    # large t or k cannot overflow/underflow.
    logs = [-t + n * math.log(t) - math.lgamma(n + 1)
            for n in range(k)]
    peak = max(logs)
    survival = math.exp(peak) * sum(
        math.exp(v - peak) for v in logs)
    return min(max(1.0 - survival, 0.0), 1.0)


def _density(x: float, k: int, lam: float) -> float:
    if x < 0 or (x == 0 and k > 1):
        return 0.0
    if x == 0:
        return lam
    return math.exp(
        k * math.log(lam) + (k - 1) * math.log(x)
        - lam * x - math.lgamma(k))


def _median(k: int, lam: float) -> float:
    lo, hi = 0.0, (k + 10 * math.sqrt(k) + 10) / lam
    for _ in range(100):
        mid = (lo + hi) / 2
        if _cdf(mid, k, lam) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _prob(op, x, k, lam):
    # Continuous: < and <= agree, point mass 0.
    if op == "=":
        return 0.0
    if op in ("<=", "≤", "<"):
        return _cdf(x, k, lam)
    return 1.0 - _cdf(x, k, lam)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    k_match = _K_RE.search(sentence)
    lambda_match = _LAMBDA_RE.search(sentence)
    if k_match is None or lambda_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    k_value = _num(k_match.group("value"))
    lam = _num(lambda_match.group("value"))
    if not k_value.is_integer() or k_value < 1:
        return [_issue(
            "invalid_configuration", claim,
            f"k = {_fmt(k_value)} is impossible: "
            "an Erlang shape k counts exponential "
            "stages, so k is a positive integer "
            "(a non-integer shape is gamma, not "
            "Erlang)")]
    if lam <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"lambda = {_fmt(lam)} is impossible: "
            "an Erlang rate lambda must be "
            "positive")]
    k = int(k_value)
    mean = k / lam
    variance = k / lam ** 2
    sd = math.sqrt(k) / lam
    second = variance + mean ** 2
    median = _median(k, lam)
    mode = (k - 1) / lam

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, k, lam)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "an Erlang CDF is the Poisson link "
            "P(X <= x) = P(N >= k) for "
            "N ~ Poisson(lambda x), here "
            f"k = {k} and lambda = {_fmt(lam)}",
            [(_density(x, k, lam) if op == "=" else None,
              "the density quoted as a point "
              "probability -- Erlang is continuous, "
              "so P(X = x) = 0 however tall the "
              "density is"),
             ((1.0 - math.exp(-lam * x))
              if op in ("<=", "≤", "<") and x > 0
              and k > 1 else None,
              "the single-stage exponential CDF "
              "1 - e^(-lambda x) quoted -- that "
              "waits for one event, not k"),
             (math.exp(-lam * x)
              if op in (">=", "≥", ">") and x > 0
              and k > 1 else None,
              "the single-stage exponential "
              "survival e^(-lambda x) quoted -- "
              "that waits for one event, not k"),
             (0.0 if expected > 0 else None,
              "0 quoted -- every x > 0 carries "
              "some Erlang mass below it, so this "
              "event has positive probability"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    # Every moment is finite: a sum of k
    # exponentials has an exponential tail.
    for match, kind, label, finite in (
            (mean_match, "wrong_mean", "mean", mean),
            (variance_match, "wrong_variance",
             "variance", variance),
            (sd_match, "wrong_standard_deviation",
             "standard deviation", sd)):
        if match is None:
            continue
        if match.group("infinite"):
            results.append(_issue(
                kind, claim,
                f"the {label} is not infinite: "
                f"an Erlang is a sum of {k} "
                "exponential stages with an "
                "exponential tail, so every moment "
                f"is finite -- the {label} equals "
                f"{_fmt(finite)}"))
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if kind in ("wrong_variance",
                    "wrong_standard_deviation") \
                and claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a {label} of {_fmt(claimed)} is "
                f"impossible: the {label} is "
                f"{_fmt(finite)}, never negative"))
            continue
        workings = {
            "wrong_mean": (
                "an Erlang mean is k/lambda -- k "
                "stages each averaging 1/lambda -- "
                f"here k = {k} and "
                f"lambda = {_fmt(lam)}"),
            "wrong_variance": (
                "an Erlang variance is k/lambda^2 "
                "-- k stages each with variance "
                "1/lambda^2 -- here "
                f"k = {k} and lambda = {_fmt(lam)}"),
            "wrong_standard_deviation": (
                "an Erlang sd is sqrt(k)/lambda, "
                f"here k = {k} and "
                f"lambda = {_fmt(lam)}"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite, claim, approx, workings,
            [(1.0 / lam
              if kind == "wrong_mean" and k > 1
              else None,
              "1/lambda quoted as the mean -- "
              "that is one exponential stage; "
              "k stages average k/lambda"),
             (k * lam if kind == "wrong_mean"
              else None,
              "k*lambda quoted as the mean -- "
              "lambda is a rate, so divide by "
              "it, not multiply"),
             (lam / k if kind == "wrong_mean"
              else None,
              "lambda/k quoted as the mean -- "
              "the mean is k/lambda"),
             (mode if kind == "wrong_mean"
              else None,
              "the mode (k - 1)/lambda quoted "
              "as the mean -- the right tail "
              "pulls the mean one stage-time "
              "above the mode"),
             (1.0 / lam ** 2
              if kind == "wrong_variance" and k > 1
              else None,
              "1/lambda^2 quoted as the "
              "variance -- that is one stage; "
              "k independent stages add to "
              "k/lambda^2"),
             (mean if kind == "wrong_variance"
              else None,
              "the mean quoted as the variance "
              "-- mean equals variance is "
              "Poisson, not Erlang"),
             (second
              if kind == "wrong_variance" else None,
              "E[X^2] quoted as the variance -- "
              "subtract mean^2 first"),
             (sd if kind == "wrong_variance"
              else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (1.0 / lam
              if kind == "wrong_standard_deviation"
              and k > 1 else None,
              "1/lambda quoted as the sd -- "
              "that is one stage; the sd of the "
              "sum is sqrt(k)/lambda"),
             (math.sqrt(second)
              if kind == "wrong_standard_deviation"
              else None,
              "sqrt(E[X^2]) quoted as the sd -- "
              "subtract mean^2 before the "
              "square root"),
             (variance
              if kind == "wrong_standard_deviation"
              else None,
              "the variance quoted as the "
              "standard deviation -- the sd is "
              "its square root")])
    if median_match is not None:
        raw = median_match.group("value")
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(claimed)} is "
                "impossible: Erlang support starts "
                "at 0"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "an Erlang median solves "
                "P(X <= m) = 0.5 via the Poisson "
                f"link, here k = {k} and "
                f"lambda = {_fmt(lam)}",
                [(mean,
                  "the mean quoted as the median "
                  "-- the right tail pulls the "
                  "mean above the median"),
                 (mode,
                  "the mode quoted as the median "
                  "-- the median sits between the "
                  "mode and the mean")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: Erlang support starts "
                "at 0"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, mode, claim, approx,
                "an Erlang mode is (k - 1)/lambda "
                f"(0 only for k = 1), here k = {k} "
                f"and lambda = {_fmt(lam)}",
                [(0.0 if k > 1 else None,
                  "0 quoted as the mode -- that is "
                  "the single-stage exponential "
                  "(k = 1); with k > 1 the density "
                  "starts at 0 and peaks at "
                  "(k - 1)/lambda"),
                 (mean,
                  "the mean quoted as the mode -- "
                  "the mode sits one stage-time "
                  "below the mean"),
                 (median,
                  "the median quoted as the mode "
                  "-- the mode sits below the "
                  "median")])
    return results


def extract_erlang(content: str) -> list[dict]:
    """Stated Erlang claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_erlang(step.content)
        results.append({
            "step": step,
            "erlang_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def erlang(traces, *,
           agent_name: str | None = None,
           tag: str | None = None,
           limit: int = 10) -> dict:
    """Audit output steps for wrong Erlang maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in ERLANG_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "erlang_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["erlang_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["erlang_claims_checked"] += checked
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
                "erlang_claims_checked": checked,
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
        checked = agent["erlang_claims_checked"]
        by_agent.append({
            **agent, "erlang_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["erlang_error_rate"] is None,
        -(a["erlang_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_erlang_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_erlang_claims": steps_with_claims,
        "erlang_claims_checked": claims_checked,
        "erlang_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "erlang_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Erlang tail/point-"
            "probability, mean, variance, "
            "standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from k and lambda "
            "stated with them -- so an Erlang "
            "distribution with k = 4 and "
            "lambda = 2 (the wait for 4 events "
            "at rate 2) has mean k/lambda = 2, "
            "variance k/lambda^2 = 1, median "
            "about 1.836, mode (k - 1)/lambda "
            "= 1.5 and P(X <= 2) = 0.5665 via "
            "the Poisson link, not the "
            "single-stage exponential mean "
            "1/lambda = 0.5, variance "
            "1/lambda^2 = 0.25, mode 0 or CDF "
            "1 - e^(-4) = 0.9817 -- k stages "
            "add. Scale-parametrised and "
            "conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes k/lambda, so wrong "
            "Erlang maths passes judging "
            "whenever its numbers are "
            "grounded -- judge_passed=true on "
            "a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero "
            "-- when none was stated."),
    }
