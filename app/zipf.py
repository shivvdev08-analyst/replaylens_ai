"""Zipf audit: P(X = k) = k^-s / zeta(s).

A Zipf variable takes integer values
k = 1, 2, 3, ... with probability
k^-s / zeta(s), where s > 1 and zeta is
the Riemann zeta function (the normalising
constant -- k^-s alone is not a
probability). For s = 2, zeta(2) = pi^2/6
= 1.6449, so P(X = 1) = 1/zeta(2) = 0.6079,
not 1/s = 0.5 and not the unnormalised 1.
The heavy tail decides which moments
exist: the mean zeta(s-1)/zeta(s) is
finite only for s > 2 (at s = 2 it is
infinite, however many samples you draw),
and the variance
zeta(s-2)/zeta(s) - mean^2 only for
s > 3. For s = 4 the mean is
zeta(3)/zeta(4) = 1.1106 and the variance
is 0.2863, not E[X^2] = zeta(2)/zeta(4)
= 1.5198 (the mean^2 subtraction is not
optional). The mode is always 1, and the
median is 1 whenever P(X = 1) >= 0.5
(s >= about 1.73); at s = 1.5 it is 2.
"Zipf distribution with s = 2, so the
mean is 2" passes judging whenever 2 is
grounded.

This audit extracts stated tail/point-
probability, mean, variance, standard-
deviation, median and mode claims and
recomputes them from s stated in the same
sentence; zeta(s) is computed by
Euler-Maclaurin summation (no new
dependency). Kinds: wrong_probability,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(s <= 1, probability outside [0, 1],
negative variance/sd, non-integer mode --
the support is the positive integers).
Correct claims are counted, so the rate
is null when none stated. Honest scope:
sentence must say "Zipf distribution"
(or Zipf-distributed / Zipf variable)
and state s with the claim -- a bare
Zipf(2) is not parsed, the finite-support
Zipf-Mandelbrot variant is not parsed,
and conditional sentences are not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

ZIPF_KINDS = (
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
    r"given\s+that|conditional|mandelbrot", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bzipf(?:ian)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_PARAM_RE = re.compile(
    rf"\bs\s*(?:is|=|:)\s*(?P<value>{_NUM})",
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


def _zeta(s: float) -> float:
    """Riemann zeta(s) for s > 1, Euler-Maclaurin."""
    n = 100
    total = sum(k ** -s for k in range(1, n))
    total += n ** (1 - s) / (s - 1) + 0.5 * n ** -s
    for order, bernoulli in ((2, 1 / 6), (4, -1 / 30),
                             (6, 1 / 42), (8, -1 / 30)):
        rising = 1.0
        for j in range(order - 1):
            rising *= s + j
        total += (bernoulli / math.factorial(order)
                  * rising * n ** (-s - order + 1))
    return total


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


def _cdf(m: int, s: float, zeta_s: float) -> float:
    """P(X <= m) for integer m (0 when m < 1)."""
    if m < 1:
        return 0.0
    if m <= 20000:
        return sum(k ** -s
                   for k in range(1, m + 1)) / zeta_s
    # Tail past m by Euler-Maclaurin, so a
    # huge stated bound stays cheap.
    tail = (m ** (1 - s) / (s - 1)
            - 0.5 * m ** -s
            + s / 12.0 * m ** (-s - 1))
    return 1.0 - tail / zeta_s


def _prob(op, x, s, zeta_s):
    if op == "=":
        if not float(x).is_integer() or x < 1:
            return 0.0
        return x ** -s / zeta_s
    if op in ("<=", "≤"):
        return _cdf(math.floor(x), s, zeta_s)
    if op == "<":
        return _cdf(math.ceil(x) - 1, s, zeta_s)
    if op in (">=", "≥"):
        return 1.0 - _cdf(math.ceil(x) - 1, s, zeta_s)
    return 1.0 - _cdf(math.floor(x), s, zeta_s)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    param_match = _PARAM_RE.search(sentence)
    if param_match is None:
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
    s = _num(param_match.group("value"))
    if s <= 1:
        return [_issue(
            "invalid_configuration", claim,
            f"s = {_fmt(s)} is impossible: a Zipf "
            "distribution needs s > 1, or zeta(s) "
            "diverges and k^-s cannot be "
            "normalised into probabilities")]
    zeta_s = _zeta(s)
    mean = _zeta(s - 1) / zeta_s if s > 2 else None
    second = _zeta(s - 2) / zeta_s if s > 3 else None
    variance = (second - mean ** 2
                if second is not None else None)
    sd = math.sqrt(variance) if variance is not None else None

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, s, zeta_s)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        point = _prob("=", x, s, zeta_s)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a Zipf variable takes each positive "
            f"integer k with probability k^-s / "
            f"zeta(s), here s = {_fmt(s)} and "
            f"zeta(s) = {_fmt(zeta_s)}",
            [(x ** -s
              if op == "=" and x >= 1 else None,
              "the unnormalised k^-s quoted -- "
              "divide by zeta(s) = "
              f"{_fmt(zeta_s)} to get a probability"),
             (1.0 / s if op == "=" and x == 1 else None,
              "1/s quoted -- P(X = 1) is "
              "1/zeta(s), and zeta(s) is not s"),
             (1.0 / x if op == "=" and x > 1 else None,
              "1/k quoted -- that is the s = 1 "
              "shape, which cannot be normalised; "
              "the mass is k^-s / zeta(s)"),
             (0.0 if expected > 0 else None,
              "0 quoted -- every positive integer "
              "carries some Zipf mass, so this "
              "event has positive probability"),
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
    # Moments exist only past their tail
    # thresholds: mean needs s > 2, variance
    # and sd need s > 3.
    for match, kind, label, finite, threshold in (
            (mean_match, "wrong_mean", "mean", mean, 2),
            (variance_match, "wrong_variance",
             "variance", variance, 3),
            (sd_match, "wrong_standard_deviation",
             "standard deviation", sd, 3)):
        if match is None:
            continue
        if finite is None:
            if match.group("infinite"):
                results.append({"kind": None,
                                "claim": claim})
            else:
                results.append(_issue(
                    kind, claim,
                    f"the {label} is infinite, not "
                    f"{_fmt(_num(match.group('value')))}: "
                    f"a Zipf {label} is finite only "
                    f"for s > {threshold}, and here "
                    f"s = {_fmt(s)} -- the heavy tail "
                    "k^-s makes the defining sum "
                    "diverge"))
            continue
        if match.group("infinite"):
            results.append(_issue(
                kind, claim,
                f"the {label} is not infinite: "
                f"s = {_fmt(s)} > {threshold}, so "
                f"the Zipf {label} equals "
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
                "a Zipf mean is zeta(s-1)/zeta(s) "
                f"for s > 2, here s = {_fmt(s)}"),
            "wrong_variance": (
                "a Zipf variance is "
                "zeta(s-2)/zeta(s) - mean^2 for "
                f"s > 3, here s = {_fmt(s)}"),
            "wrong_standard_deviation": (
                "a Zipf sd is the square root of "
                "zeta(s-2)/zeta(s) - mean^2 for "
                f"s > 3, here s = {_fmt(s)}"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite, claim, approx, workings,
            [(s / (s - 1)
              if kind == "wrong_mean" else None,
              "s/(s - 1) quoted as the mean -- "
              "that is a Pareto-style ratio; the "
              "Zipf mean is zeta(s-1)/zeta(s)"),
             (1.0 / (s - 1)
              if kind == "wrong_mean" else None,
              "1/(s - 1) quoted as the mean -- "
              "the Zipf mean is "
              "zeta(s-1)/zeta(s)"),
             (1.0 if kind == "wrong_mean" else None,
              "1 quoted as the mean -- that is "
              "the mode; the mean sits above it "
              "because of the right tail"),
             (second
              if kind == "wrong_variance" else None,
              "E[X^2] = zeta(s-2)/zeta(s) quoted "
              "as the variance -- subtract "
              "mean^2 first"),
             (mean ** 2
              if kind == "wrong_variance"
              and mean is not None else None,
              "mean^2 quoted as the variance -- "
              "the variance is E[X^2] - mean^2"),
             (sd if kind == "wrong_variance" else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (math.sqrt(second)
              if kind == "wrong_standard_deviation"
              and second is not None else None,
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
        below = _prob("<=", math.floor(claimed), s, zeta_s)
        above = _prob(">=", math.ceil(claimed), s, zeta_s)
        if below >= 0.5 - 1e-9 and above >= 0.5 - 1e-9:
            results.append({"kind": None, "claim": claim})
        else:
            med = 1
            while _cdf(med, s, zeta_s) < 0.5:
                med += 1
            _check(
                results, "wrong_median", "the median",
                raw, float(med), claim, approx,
                "a Zipf median is any m with "
                "P(X <= m) >= 0.5 and "
                "P(X >= m) >= 0.5 -- the mass "
                "piles up at small k, so here "
                f"the median is {med}",
                [(mean,
                  "the mean quoted as the median "
                  "-- the heavy right tail pulls "
                  "the mean above the median"),
                 (float(med + 1),
                  "one past the median -- half "
                  "the mass is already reached "
                  f"at {med}")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if not claimed.is_integer():
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: the support is the "
                "positive integers, so the mode "
                "is a positive integer"))
        elif claimed == 1:
            results.append({"kind": None, "claim": claim})
        else:
            results.append(_issue(
                "wrong_mode", claim,
                f"the mode is 1, not {_fmt(claimed)}: "
                "k^-s decreases in k, so k = 1 "
                "carries the largest mass "
                f"1/zeta(s) = {_fmt(1.0 / zeta_s)}"))
    return results


def extract_zipf(content: str) -> list[dict]:
    """Stated Zipf claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_zipf(step.content)
        results.append({
            "step": step,
            "zipf_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def zipf(traces, *,
         agent_name: str | None = None,
         tag: str | None = None,
         limit: int = 10) -> dict:
    """Audit output steps for wrong Zipf maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in ZIPF_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "zipf_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["zipf_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["zipf_claims_checked"] += checked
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
                "zipf_claims_checked": checked,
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
        checked = agent["zipf_claims_checked"]
        by_agent.append({
            **agent, "zipf_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["zipf_error_rate"] is None,
        -(a["zipf_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_zipf_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_zipf_claims": steps_with_claims,
        "zipf_claims_checked": claims_checked,
        "zipf_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "zipf_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Zipf tail/point-probability, "
            "mean, variance, standard-deviation, "
            "median and mode claims in output "
            "steps are recomputed from s stated "
            "with them -- so a Zipf distribution "
            "with s = 2 has P(X = 1) = "
            "1/zeta(2) = 0.6079, median and "
            "mode 1, and an infinite mean "
            "(finite only for s > 2; variance "
            "only for s > 3), not P(X = 1) = "
            "1/s = 0.5, a mean of 2, or the "
            "unnormalised k^-s as a probability "
            "-- divide by zeta(s) first. "
            "Conditional and Zipf-Mandelbrot "
            "sentences are not parsed. The "
            "judge checks that numbers appear "
            "in evidence, never recomputes "
            "zeta(s), so wrong Zipf maths "
            "passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst step "
            "is exactly that case. Correct "
            "claims are counted, so the rate "
            "is null -- not zero -- when none "
            "was stated."),
    }
