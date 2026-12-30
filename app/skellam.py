"""Skellam audit: variance adds, mean subtracts.

A Skellam variable is the difference of two
independent Poisson counts, X = N1 - N2 with
means mu1 and mu2 (goals for minus goals
against, arrivals minus departures). The
mean subtracts, mu1 - mu2, but the variance
adds, mu1 + mu2, because Var(-N2) = Var(N2):
subtracting a random count adds its
uncertainty, it never cancels it. For
mu1 = 5, mu2 = 3: mean 2, variance 8 (not
mu1 - mu2 = 2, and not the mean quoted as a
Poisson-style variance), sd 2.8284, median
and mode 2, P(X = 0) = 0.1131, P(X < 0) =
0.1851. The support is every integer, so a
negative difference is always possible --
P(X < 0) = 0 is wrong however large mu1 is
-- and every moment exists, so an infinite
mean/variance claim is always wrong.
"Skellam distribution with mu1 = 5 and
mu2 = 3, so the variance is 2" passes
judging whenever 2 is grounded.

This audit extracts stated tail/point-
probability, mean, variance, standard-
deviation, median and mode claims and
recomputes them from mu1 and mu2 stated in
the same sentence; probabilities, median
and mode come from the exact convolution
sum over the second count. Kinds:
wrong_probability, wrong_mean,
wrong_variance, wrong_standard_deviation,
wrong_median, wrong_mode,
invalid_configuration (mu1/mu2 not
positive, probability outside [0, 1],
negative variance/sd, non-integer mode --
the support is the integers). Correct
claims are counted, so the rate is null
when none stated. Honest scope: sentence
must say "Skellam distribution" (or
Skellam-distributed / Skellam variable)
and state both mu1 and mu2 with the claim
-- a bare Skellam(5, 3) is not parsed and
conditional sentences are not parsed.
Probability/median/mode claims are only
recomputed when mu1 + mu2 <= 500 (the exact
sum stays cheap); mean/variance/sd always
are. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

SKELLAM_KINDS = (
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
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bskellam[-\s]*(?:distribution|distributed|variable)",
    re.IGNORECASE)
_MU_RES = {
    1: re.compile(
        rf"\b(?:mu|μ)[_\s]?1\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    2: re.compile(
        rf"\b(?:mu|μ)[_\s]?2\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
}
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
        # Probabilities live in [0, 1] and the
        # median/mode are integers, so an
        # integer claim ("P(X < 0) = 0") must
        # not inherit a 0.5 rounding tolerance
        # that swallows the trap.
        tolerance = min(tolerance, 0.05)
    if abs(claimed - expected) <= tolerance:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(tolerance, 0.000001), expected, traps)
    results.append(_issue(kind, claim, detail))


def _pmf(k: int, mu1: float, mu2: float) -> float:
    """Exact P(X = k): sum over the second count."""
    spread = 15.0 * math.sqrt(mu2 + 1.0) + 10.0
    lo = max(0, int(mu2 - spread), -k)
    hi = int(mu2 + spread) + 1
    total = 0.0
    for j in range(lo, hi + 1):
        a = j + k
        total += math.exp(
            -mu1 + a * math.log(mu1) - math.lgamma(a + 1)
            - mu2 + j * math.log(mu2) - math.lgamma(j + 1))
    return total


def _prob(op, x, mu1, mu2):
    """Exact P(X op x) for integer-supported X."""
    mean, sd = mu1 - mu2, math.sqrt(mu1 + mu2)
    lo = int(math.floor(mean - 15.0 * sd)) - 2
    hi = int(math.ceil(mean + 15.0 * sd)) + 2
    if op == "=":
        return _pmf(int(x), mu1, mu2) \
            if float(x).is_integer() else 0.0
    if op in ("<=", "≤"):
        top = int(math.floor(x))
        return sum(_pmf(k, mu1, mu2)
                   for k in range(lo, top + 1))
    if op == "<":
        top = int(math.ceil(x)) - 1
        return sum(_pmf(k, mu1, mu2)
                   for k in range(lo, top + 1))
    if op in (">=", "≥"):
        bottom = int(math.ceil(x))
        return sum(_pmf(k, mu1, mu2)
                   for k in range(bottom, hi + 1))
    # ">"
    bottom = int(math.floor(x)) + 1
    return sum(_pmf(k, mu1, mu2)
               for k in range(bottom, hi + 1))


def _median(mu1, mu2):
    mean, sd = mu1 - mu2, math.sqrt(mu1 + mu2)
    k = int(math.floor(mean - 15.0 * sd)) - 2
    cdf = 0.0
    while cdf < 0.5:
        cdf += _pmf(k, mu1, mu2)
        k += 1
    return k - 1


def _mode(mu1, mu2):
    mean, sd = mu1 - mu2, math.sqrt(mu1 + mu2)
    lo = int(math.floor(mean - 6.0 * sd)) - 2
    hi = int(math.ceil(mean + 6.0 * sd)) + 2
    return max(range(lo, hi + 1),
               key=lambda k: _pmf(k, mu1, mu2))


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_matches = {i: pat.search(sentence)
                  for i, pat in _MU_RES.items()}
    if mu_matches[1] is None or mu_matches[2] is None:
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
    mu1 = _num(mu_matches[1].group("value"))
    mu2 = _num(mu_matches[2].group("value"))
    if mu1 <= 0 or mu2 <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"mu1 = {_fmt(mu1)}, mu2 = {_fmt(mu2)} "
            "is impossible: both are Poisson "
            "means, so each is strictly positive")]
    exact = mu1 + mu2 <= 500.0
    mean, variance = mu1 - mu2, mu1 + mu2
    sd = math.sqrt(variance)

    if exact:
        for match in px_matches:
            op, raw_x, raw = (match.group("op"),
                              match.group("x"),
                              match.group("value"))
            x = _num(raw_x)
            label = f"P(X {op} {_fmt(x)})"
            claimed = _num(raw.replace("%", "").strip())
            if "%" in raw:
                claimed /= 100.0
            expected = _prob(op, x, mu1, mu2)
            if claimed < 0 or claimed > 1:
                results.append(_issue(
                    "invalid_configuration", claim,
                    f"a probability of {_fmt(claimed)} is "
                    "impossible: probabilities lie between "
                    f"0 and 1 ({label} = {_fmt(expected)})"))
                continue
            point = (_pmf(int(x), mu1, mu2)
                     if float(x).is_integer() else 0.0)
            _check(
                results, "wrong_probability", label, raw,
                expected, claim, approx,
                "a Skellam variable is the difference "
                "of two Poisson counts, so its "
                "support is every integer and its "
                "probabilities come from convolving "
                "the two Poisson masses",
                [(0.0 if expected > 0.001 else None,
                  "0 quoted -- the support is every "
                  "integer, so this event always "
                  "carries some probability, however "
                  "far mu1 sits from mu2"),
                 (1.0 - expected,
                  "the wrong tail -- that is the "
                  "probability of the complementary "
                  "event"),
                 (expected - point
                  if op in ("<=", "≤", ">=", "≥")
                  else None,
                  "the point mass at the boundary "
                  "dropped -- <= and >= include "
                  f"P(X = {_fmt(x)}) = {_fmt(point)}"),
                 (expected + point
                  if op in ("<", ">") else None,
                  "the point mass at the boundary "
                  "added -- < and > exclude "
                  f"P(X = {_fmt(x)}) = {_fmt(point)}")],
                percent="%" in raw)
    # All moments exist: an infinite claim is wrong.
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
                f"the {label} is not infinite: a "
                "Skellam variable is a difference "
                "of Poisson counts, so every "
                f"moment exists and the {label} "
                f"equals {_fmt(finite)}"))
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
                "a Skellam mean is mu1 - mu2, the "
                "first Poisson mean minus the "
                "second"),
            "wrong_variance": (
                "a Skellam variance is mu1 + mu2 "
                "-- variances add even when the "
                "counts subtract, because "
                "Var(-N2) = Var(N2)"),
            "wrong_standard_deviation": (
                "a Skellam sd is sqrt(mu1 + mu2)"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite, claim, approx, workings,
            [(mu1 + mu2 if kind == "wrong_mean" else None,
              "mu1 + mu2 quoted as the mean -- "
              "that is the variance; the mean "
              "subtracts, mu1 - mu2"),
             (mu2 - mu1 if kind == "wrong_mean" else None,
              "mu2 - mu1 quoted as the mean -- "
              "the sign is flipped; the mean "
              "is mu1 - mu2"),
             (0.0 if kind == "wrong_mean"
              and mu1 != mu2 else None,
              "0 quoted as the mean -- that "
              "needs mu1 = mu2; the mean here "
              "is mu1 - mu2"),
             (mu1 - mu2
              if kind == "wrong_variance" else None,
              "mu1 - mu2 quoted as the variance "
              "-- that is the mean; subtracting "
              "a count adds its variance, so "
              "the variance is mu1 + mu2"),
             (abs(mu1 - mu2)
              if kind == "wrong_variance"
              and mu1 < mu2 else None,
              "|mu1 - mu2| quoted as the "
              "variance -- that is the size of "
              "the mean; the variance is "
              "mu1 + mu2"),
             (mu1 if kind == "wrong_variance" else None,
              "mu1 quoted as the variance -- "
              "that counts only the first "
              "Poisson count; the second adds "
              "mu2 more"),
             (sd if kind == "wrong_variance" else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (math.sqrt(abs(mu1 - mu2))
              if kind == "wrong_standard_deviation"
              and mu1 != mu2 else None,
              "sqrt(|mu1 - mu2|) quoted as the "
              "sd -- the variance inside the "
              "root is mu1 + mu2, not the "
              "difference"),
             (variance
              if kind == "wrong_standard_deviation"
              else None,
              "the variance quoted as the "
              "standard deviation -- the sd is "
              "its square root")])
    if exact and median_match is not None:
        raw = median_match.group("value")
        claimed = _num(raw)
        # Any m with P(X <= m) >= 0.5 and
        # P(X >= m) >= 0.5 is a median.
        below = _prob("<=", math.floor(claimed), mu1, mu2)
        above = _prob(">=", math.ceil(claimed), mu1, mu2)
        if below >= 0.5 - 1e-9 and above >= 0.5 - 1e-9:
            results.append({"kind": None, "claim": claim})
        else:
            _check(
                results, "wrong_median", "the median",
                raw, float(_median(mu1, mu2)), claim,
                approx,
                "a Skellam median is where the "
                "convolved Poisson masses first "
                "reach half the probability",
                [(mean,
                  "the mean value quoted as the "
                  "median -- the median is an "
                  "integer where the cumulative "
                  "mass reaches one half")])
    if exact and mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if not claimed.is_integer():
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: the support is the "
                "integers, so the mode is an "
                f"integer (here {_mode(mu1, mu2)})"))
        elif _pmf(int(claimed), mu1, mu2) >= \
                _pmf(_mode(mu1, mu2), mu1, mu2) - 1e-12:
            results.append({"kind": None, "claim": claim})
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, float(_mode(mu1, mu2)), claim,
                approx,
                "a Skellam mode is the integer "
                "carrying the largest convolved "
                "Poisson mass",
                [(round(mean),
                  "the rounded mean quoted as the "
                  "mode -- the mode is whichever "
                  "integer carries the most mass")])
    return results


def extract_skellam(content: str) -> list[dict]:
    """Stated Skellam-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_skellam(step.content)
        results.append({
            "step": step,
            "skellam_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def skellam(traces, *,
              agent_name: str | None = None,
              tag: str | None = None,
              limit: int = 10) -> dict:
    """Audit output steps for wrong Skellam maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in SKELLAM_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "skellam_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["skellam_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["skellam_claims_checked"] += checked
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
                "skellam_claims_checked": checked,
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
        checked = agent["skellam_claims_checked"]
        by_agent.append({
            **agent, "skellam_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["skellam_error_rate"] is None,
        -(a["skellam_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_skellam_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_skellam_claims": steps_with_claims,
        "skellam_claims_checked": claims_checked,
        "skellam_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "skellam_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Skellam tail/point-"
            "probability, mean, variance, "
            "standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from mu1 and mu2 "
            "stated with them -- so a Skellam "
            "distribution with mu1 = 5 and "
            "mu2 = 3 has mean 2, variance 8, "
            "sd 2.8284, median and mode 2, "
            "P(X = 0) = 0.1131 and P(X < 0) = "
            "0.1851, not a variance of "
            "mu1 - mu2 = 2 (variances add "
            "even when means subtract), a "
            "mean of mu1 + mu2, or zero "
            "probability below zero -- the "
            "support is every integer. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, "
            "never recomputes mu1 + mu2, so "
            "wrong Skellam maths passes "
            "judging whenever its numbers "
            "are grounded -- judge_passed="
            "true on a worst step is exactly "
            "that case. Correct claims are "
            "counted, so the rate is null -- "
            "not zero -- when none was "
            "stated."),

    }
