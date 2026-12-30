"""Discrete uniform audit: n = b - a + 1 values.

A discrete uniform variable takes every
integer in {a, ..., b} with equal
probability 1/n, where n = b - a + 1 (a fair
die is a = 1, b = 6, n = 6). The mean is
(a + b)/2 = 3.5, the variance is
(n^2 - 1)/12 = 35/12 = 2.9167 -- not the
continuous uniform (b - a)^2/12 = 2.0833,
and not n^2/12 = 3 -- and the sd is
sqrt(35/12) = 1.7078. P(X = 6) = 1/6 =
0.1667, not 1/(b - a) = 0.2: both endpoints
count, so there are b - a + 1 values, not
b - a. Any m with P(X <= m) >= 0.5 and
P(X >= m) >= 0.5 is a median (for the die
the whole interval [3, 4], so 3, 3.5 and 4
are all correct), and every support value
is a mode, so any integer in [a, b] is a
correct mode and only a value outside the
support is wrong. The support is bounded,
so every moment exists and an infinite
mean/variance claim is always wrong.
"Discrete uniform distribution with a = 1
and b = 6, so the variance is 2.0833"
passes judging whenever 2.0833 is grounded.

This audit extracts stated tail/point-
probability, mean, variance, standard-
deviation, median and mode claims and
recomputes them from integer a and b stated
in the same sentence; probabilities are
exact counts over the support. Kinds:
wrong_probability, wrong_mean,
wrong_variance, wrong_standard_deviation,
wrong_median, wrong_mode,
invalid_configuration (a > b, non-integer
a/b, probability outside [0, 1], negative
variance/sd, non-integer mode -- the
support is the integers in [a, b]). Correct
claims are counted, so the rate is null
when none stated. Honest scope: sentence
must say "discrete uniform distribution"
(or discrete-uniform-distributed /
discrete uniform variable) and state both
a and b with the claim -- a bare
DiscreteUniform(1, 6) is not parsed and
conditional sentences are not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

DISCRETE_UNIFORM_KINDS = (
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
    r"\bdiscrete[-\s]+uniform[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_PARAM_RES = {
    "a": re.compile(
        rf"\ba\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    "b": re.compile(
        rf"\bb\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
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
        # median/mode sit on a small integer
        # support, so an integer claim
        # ("P(X = 7) = 0" aside, "median = 3")
        # must not inherit a 0.5 rounding
        # tolerance that swallows the trap.
        tolerance = min(tolerance, 0.05)
    # An exact named-trap value (variance = 3
    # is n^2/12 for the die) is flagged even
    # when an integer claim's rounding
    # tolerance would swallow it; "about"
    # still widens tolerance past it.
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


def _prob(op, x, a, b):
    """Exact P(X op x) by counting {a, ..., b}."""
    n = b - a + 1
    if op == "=":
        inside = float(x).is_integer() and a <= x <= b
        return 1.0 / n if inside else 0.0
    if op in ("<=", "≤"):
        top = min(b, int(math.floor(x)))
        count = max(0, top - a + 1)
    elif op == "<":
        top = min(b, int(math.ceil(x)) - 1)
        count = max(0, top - a + 1)
    elif op in (">=", "≥"):
        bottom = max(a, int(math.ceil(x)))
        count = max(0, b - bottom + 1)
    else:  # ">"
        bottom = max(a, int(math.floor(x)) + 1)
        count = max(0, b - bottom + 1)
    return count / n


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    param_matches = {k: pat.search(sentence)
                     for k, pat in _PARAM_RES.items()}
    if param_matches["a"] is None \
            or param_matches["b"] is None:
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
    a = _num(param_matches["a"].group("value"))
    b = _num(param_matches["b"].group("value"))
    if not a.is_integer() or not b.is_integer() or a > b:
        return [_issue(
            "invalid_configuration", claim,
            f"a = {_fmt(a)}, b = {_fmt(b)} "
            "is impossible: a discrete uniform "
            "support is the integers {a, ..., b}, "
            "so a and b are integers with a <= b")]
    a, b = int(a), int(b)
    n = b - a + 1
    mean = (a + b) / 2.0
    variance = (n * n - 1) / 12.0
    sd = math.sqrt(variance)
    cont_variance = (b - a) ** 2 / 12.0

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, a, b)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        point = _prob("=", x, a, b)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a discrete uniform variable takes "
            f"each of the n = b - a + 1 = {n} "
            f"integers in {{{a}, ..., {b}}} with "
            f"probability 1/{n}, so probabilities "
            "are exact counts over that support",
            [(1.0 / (b - a)
              if op == "=" and b > a else None,
              "1/(b - a) quoted -- both endpoints "
              "count, so there are n = b - a + 1 "
              f"= {n} values and each carries "
              f"1/{n}"),
             (1.0 / n if expected == 0 else None,
              "a support value's 1/n quoted for "
              "an event outside the support "
              f"{{{a}, ..., {b}}} -- its "
              "probability is 0"),
             (0.0 if expected > 0 else None,
              "0 quoted -- this event contains "
              "support values, so it carries "
              "some probability"),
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
    # Bounded support: every moment exists, so
    # an infinite claim is always wrong.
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
                "discrete uniform variable has "
                f"bounded support {{{a}, ..., {b}}}, "
                "so every moment exists and the "
                f"{label} equals {_fmt(finite)}"))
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
                "a discrete uniform mean is "
                "(a + b)/2, the midpoint of the "
                "support"),
            "wrong_variance": (
                "a discrete uniform variance is "
                f"(n^2 - 1)/12 with n = b - a + 1 "
                f"= {n}"),
            "wrong_standard_deviation": (
                "a discrete uniform sd is "
                "sqrt((n^2 - 1)/12) with "
                f"n = b - a + 1 = {n}"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite, claim, approx, workings,
            [((b - a) / 2.0
              if kind == "wrong_mean" else None,
              "(b - a)/2 quoted as the mean -- "
              "that is half the range; the mean "
              "is the midpoint (a + b)/2"),
             (float(b - a)
              if kind == "wrong_mean" else None,
              "b - a quoted as the mean -- that "
              "is the range; the mean is "
              "(a + b)/2"),
             (cont_variance
              if kind == "wrong_variance" else None,
              "(b - a)^2/12 quoted as the "
              "variance -- that is the "
              "continuous uniform variance; the "
              "discrete variance is (n^2 - 1)/12 "
              f"with n = {n}"),
             (n * n / 12.0
              if kind == "wrong_variance" else None,
              "n^2/12 quoted as the variance -- "
              "the -1 matters: the discrete "
              "variance is (n^2 - 1)/12"),
             (sd if kind == "wrong_variance" else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (math.sqrt(cont_variance)
              if kind == "wrong_standard_deviation"
              else None,
              "sqrt((b - a)^2/12) quoted as the "
              "sd -- that is the continuous "
              "uniform sd; the discrete sd is "
              "sqrt((n^2 - 1)/12)"),
             (variance
              if kind == "wrong_standard_deviation"
              else None,
              "the variance quoted as the "
              "standard deviation -- the sd is "
              "its square root")])
    if median_match is not None:
        raw = median_match.group("value")
        claimed = _num(raw)
        # Any m with P(X <= m) >= 0.5 and
        # P(X >= m) >= 0.5 is a median; for the
        # die that is the whole interval [3, 4].
        below = _prob("<=", math.floor(claimed), a, b)
        above = _prob(">=", math.ceil(claimed), a, b)
        if below >= 0.5 - 1e-9 and above >= 0.5 - 1e-9:
            results.append({"kind": None, "claim": claim})
        else:
            med_lo = a + math.ceil(n / 2) - 1
            med_hi = a + n // 2
            _check(
                results, "wrong_median", "the median",
                raw, mean, claim, approx,
                "a discrete uniform median is any "
                "m with P(X <= m) >= 0.5 and "
                "P(X >= m) >= 0.5 -- here the "
                f"interval [{med_lo}, {med_hi}]",
                [(float(a),
                  "a, the bottom of the support, "
                  "quoted as the median -- half "
                  "the mass must sit on each side"),
                 (float(b),
                  "b, the top of the support, "
                  "quoted as the median -- half "
                  "the mass must sit on each side")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if not claimed.is_integer():
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: the support is the "
                f"integers in {{{a}, ..., {b}}}, "
                "so the mode is an integer in "
                "that range"))
        elif a <= claimed <= b:
            # Every support value carries the
            # same mass 1/n, so each is a mode.
            results.append({"kind": None, "claim": claim})
        else:
            results.append(_issue(
                "wrong_mode", claim,
                f"the mode is not {_fmt(claimed)}: "
                "every support value carries the "
                f"same mass 1/{n}, so every integer "
                f"in {{{a}, ..., {b}}} is a mode "
                "and a value outside the support "
                "is not"))
    return results


def extract_discrete_uniform(content: str) -> list[dict]:
    """Stated discrete-uniform claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_discrete_uniform(step.content)
        results.append({
            "step": step,
            "discrete_uniform_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def discrete_uniform(traces, *,
                     agent_name: str | None = None,
                     tag: str | None = None,
                     limit: int = 10) -> dict:
    """Audit output steps for wrong discrete uniform maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in DISCRETE_UNIFORM_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "discrete_uniform_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["discrete_uniform_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["discrete_uniform_claims_checked"] += checked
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
                "discrete_uniform_claims_checked": checked,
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
        checked = agent["discrete_uniform_claims_checked"]
        by_agent.append({
            **agent, "discrete_uniform_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["discrete_uniform_error_rate"] is None,
        -(a["discrete_uniform_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_discrete_uniform_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_discrete_uniform_claims": steps_with_claims,
        "discrete_uniform_claims_checked": claims_checked,
        "discrete_uniform_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "discrete_uniform_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated discrete uniform tail/point-"
            "probability, mean, variance, "
            "standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from integer a and b "
            "stated with them -- so a discrete "
            "uniform distribution with a = 1 "
            "and b = 6 (a fair die, n = 6) has "
            "mean 3.5, variance (n^2 - 1)/12 = "
            "2.9167, sd 1.7078, any median in "
            "[3, 4], every support value a "
            "mode, and P(X = 6) = 1/6 = 0.1667, "
            "not the continuous uniform "
            "variance (b - a)^2/12 = 2.0833, "
            "n^2/12 = 3, a mean of (b - a)/2 = "
            "2.5, or P(X = 6) = 1/(b - a) = "
            "0.2 -- both endpoints count, so "
            "there are b - a + 1 values. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, "
            "never recomputes (n^2 - 1)/12, so "
            "wrong discrete uniform maths "
            "passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst step "
            "is exactly that case. Correct "
            "claims are counted, so the rate "
            "is null -- not zero -- when none "
            "was stated."),

    }
