"""Kumaraswamy audit: it is not Beta(a, b).

A Kumaraswamy variable (shapes a > 0 and
b > 0) lives on (0, 1) with CDF
1-(1-x^a)^b -- a Beta-like distribution
for proportions/rates, popular because
that CDF and the quantile function are
closed-form where Beta's are not. The
resemblance is the trap: the mean is
b*B(1+1/a, b), not Beta's a/(a+b), the
median is (1-2^(-1/b))^(1/a) (not 0.5 in
general), and an interior mode
((a-1)/(a*b-1))^(1/a) exists only for
a > 1 and b > 1 -- otherwise the density
peaks at an endpoint (0 for a <= 1 <= b,
1 for b <= 1 <= a, both ends when
a, b < 1, flat when a = b = 1). Bounded
support also means every moment exists:
claiming an infinite mean/variance is
always wrong here, unlike the heavy-
tailed audits. "Kumaraswamy distribution
with a = 2 and b = 3, so the mean is
0.4" passes judging whenever 0.4 is
grounded, even though 0.4 is the Beta
mean: the true mode is 0.4472, median
0.4542, mean 0.4571, variance 0.0410,
sd 0.2025, P(X <= 0.5) = 0.5781 and
f(0.5) = 1.6875, and quoting that density
as P(X = 0.5) confuses a density with a
point probability (always 0).

This audit extracts stated tail/point-
probability, density, mean, variance,
standard-deviation, median and mode claims
and recomputes them from a and b stated
in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(a/b <= 0, probability outside [0, 1],
mean/median/mode outside [0, 1],
variance above 0.25 or sd above 0.5 --
the maxima on [0, 1] -- negative
variance/sd/density).
Correct claims are counted, so the rate is
null when none stated. Honest scope:
sentence must say "kumaraswamy
distribution" (or Kumaraswamy-distributed)
and state a and b with the claim -- a
bare Kumaraswamy(a, b) pair is not parsed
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

KUMARASWAMY_KINDS = (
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
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bkumaraswamy[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_A_RES = (
    re.compile(
        rf"\bshape\s+a\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\ba\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_B_RES = (
    re.compile(
        rf"\bshape\s+b\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bb\s*(?:is|=|:)\s*(?P<value>{_NUM})",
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
    if abs(claimed - expected) <= tolerance:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(tolerance, 0.000001), expected, traps)
    results.append(_issue(kind, claim, detail))


def _cdf(x, a, b):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return 1.0 - (1.0 - x ** a) ** b


def _density(x, a, b):
    if x < 0 or x > 1:
        return 0.0
    if x == 0:
        if a > 1.0:
            return 0.0
        if a == 1.0:
            return b
        return math.inf
    if x == 1:
        if b > 1.0:
            return 0.0
        if b == 1.0:
            return a
        return math.inf
    return a * b * x ** (a - 1.0) * (1.0 - x ** a) ** (b - 1.0)


def _moment(r, a, b):
    # E[X^r] = b * B(1 + r/a, b).
    return (b * math.gamma(1.0 + r / a) * math.gamma(b)
            / math.gamma(1.0 + r / a + b))


def _mean(a, b):
    return _moment(1.0, a, b)


def _variance(a, b):
    return _moment(2.0, a, b) - _mean(a, b) ** 2


def _median(a, b):
    return (1.0 - 2.0 ** (-1.0 / b)) ** (1.0 / a)


def _mode(a, b):
    """Interior mode, endpoint peak, or None.

    None means no single mode: a = b = 1 is
    uniform (every point in [0, 1] peaks) and
    a, b < 1 is U-shaped (both endpoints peak).
    """
    if a > 1.0 and b > 1.0:
        return ((a - 1.0) / (a * b - 1.0)) ** (1.0 / a)
    if a == 1.0 and b == 1.0:
        return None
    if a < 1.0 and b < 1.0:
        return None
    if a <= 1.0:
        return 0.0
    return 1.0


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    a_match = _first(_A_RES, sentence)
    b_match = _first(_B_RES, sentence)
    if a_match is None or b_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    density_matches = [
        match for pat in _DENSITY_RES
        for match in pat.finditer(sentence)]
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
    a = _num(a_match.group("value"))
    b = _num(b_match.group("value"))
    if a <= 0 or b <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"a = {_fmt(a)}, b = {_fmt(b)} is "
            "impossible: the Kumaraswamy shapes "
            "a and b must both be positive -- "
            "they shape the density on (0, 1)")]

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        if op == "=":
            expected = 0.0
        elif op in ("<=", "≤", "<"):
            expected = _cdf(x, a, b)
        else:
            expected = 1.0 - _cdf(x, a, b)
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
            f"Kumaraswamy distribution with a = "
            f"{_fmt(a)} and b = {_fmt(b)}: "
            "P(X <= x) = 1-(1-x^a)^b on (0, 1) "
            "(0 at and below 0, 1 at and above "
            "1) -- the closed-form CDF Beta "
            "does not have",
            [(_density(x, a, b) if op == "="
              and math.isfinite(_density(x, a, b))
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - 0.5) <= 1e-9
              and op != "=" else None,
              "0.5 quoted at x = 0.5 -- half the "
              "support is not half the mass; "
              "P(X <= 0.5) = 1-(1-0.5^a)^b "
              "depends on both shapes"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the CDF and survival sum to 1")],
            percent="%" in raw)
    for match in density_matches:
        x, raw = _num(match.group("x")), match.group("value")
        label = f"the density f({_fmt(x)})"
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a density of {_fmt(_num(raw))} is "
                "impossible: densities are never "
                "negative (here the density is "
                + (f"{_fmt(_density(x, a, b))})"
                   if math.isfinite(_density(x, a, b))
                   else "unbounded)")))
            continue
        if not math.isfinite(_density(x, a, b)):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is not {_fmt(_num(raw))}: "
                "the Kumaraswamy density is "
                "unbounded at this endpoint "
                "(a < 1 at x = 0, b < 1 at "
                "x = 1), so no finite density "
                "holds there"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, a, b), claim, approx,
            "a Kumaraswamy density is "
            "a*b*x^(a-1)*(1-x^a)^(b-1) on "
            "(0, 1), 0 outside -- it can "
            "exceed 1, which no probability can",
            [(_cdf(x, a, b),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x")])
    # Bounded support: every moment exists, so an
    # infinite claim is always wrong.
    for match, kind, label, finite in (
            (mean_match, "wrong_mean", "mean",
             lambda: _mean(a, b)),
            (variance_match, "wrong_variance",
             "variance", lambda: _variance(a, b)),
            (sd_match, "wrong_standard_deviation",
             "standard deviation",
             lambda: math.sqrt(_variance(a, b)))):
        if match is None:
            continue
        if match.group("infinite"):
            results.append(_issue(
                kind, claim,
                f"the {label} is not infinite: a "
                "Kumaraswamy variable lives on "
                f"(0, 1), so every moment exists "
                f"and the {label} equals "
                f"{_fmt(finite())}"))
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if kind == "wrong_mean" and not 0 <= claimed <= 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(claimed)} is "
                "impossible: the support is (0, 1), "
                "so the mean lies inside it (here "
                f"{_fmt(finite())})"))
            continue
        if kind == "wrong_variance" and (
                claimed < 0 or claimed > 0.25):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(claimed)} is "
                "impossible: a variable on [0, 1] "
                "has variance between 0 and 0.25 "
                f"(here {_fmt(finite())})"))
            continue
        if kind == "wrong_standard_deviation" and (
                claimed < 0 or claimed > 0.5):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(claimed)} is impossible: a "
                "variable on [0, 1] has sd between "
                f"0 and 0.5 (here {_fmt(finite())})"))
            continue
        workings = {
            "wrong_mean": (
                "a Kumaraswamy mean is "
                "b*B(1+1/a, b) -- Beta's a/(a+b) "
                "is a different distribution"),
            "wrong_variance": (
                "a Kumaraswamy variance is "
                "E[X^2] - mean^2 with E[X^r] = "
                "b*B(1+r/a, b)"),
            "wrong_standard_deviation": (
                "a Kumaraswamy sd is the square "
                "root of E[X^2] - mean^2 with "
                "E[X^r] = b*B(1+r/a, b)"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite(), claim, approx, workings,
            [(a / (a + b) if kind == "wrong_mean"
              else None,
              "a/(a+b) quoted as the mean -- that "
              "is the Beta(a, b) mean; Kumaraswamy "
              "only resembles Beta, its mean is "
              "b*B(1+1/a, b)"),
             (_median(a, b)
              if kind == "wrong_mean" else None,
              "the median quoted as the mean -- "
              "the median is (1-2^(-1/b))^(1/a), "
              "a different summary from the mean"),
             (_mode(a, b)
              if kind == "wrong_mean" else None,
              "the mode quoted as the mean -- "
              "the mode is where the density "
              "peaks, not the mean"),
             (_mean(a, b) * (1.0 - _mean(a, b))
              if kind == "wrong_variance" else None,
              "mean*(1-mean) quoted as the "
              "variance -- that is a Bernoulli "
              "variance; a continuous proportion "
              "is less spread than a coin flip "
              "with the same mean"),
             (math.sqrt(_variance(a, b))
              if kind == "wrong_variance" else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (_variance(a, b)
              if kind == "wrong_standard_deviation"
              else None,
              "the variance quoted as the "
              "standard deviation -- the sd is "
              "its square root")])
    if median_match is not None:
        raw = median_match.group("value")
        if not 0 <= _num(raw) <= 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                "impossible: the support is (0, 1), "
                "so the median lies inside it (here "
                f"{_fmt(_median(a, b))})"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, _median(a, b), claim, approx,
                "a Kumaraswamy median is "
                "(1-2^(-1/b))^(1/a) (half the "
                "mass lies above it, inside "
                "(0, 1))",
                [(0.5,
                  "0.5 quoted as the median -- "
                  "half the support is not half "
                  "the mass unless the shapes "
                  "make it so"),
                 (_mode(a, b),
                  "the mode quoted as the median -- "
                  "the density peak is not the "
                  "half-mass point"),
                 (_mean(a, b),
                  "the mean quoted as the median -- "
                  "the mean and median are "
                  "different summaries here")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        mode = _mode(a, b)
        if not 0 <= claimed <= 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: the support is (0, 1), "
                "so the density peaks inside it "
                "or at an endpoint"))
        elif mode is None:
            # Uniform: any point peaks. U-shaped:
            # both endpoints peak.
            if a == 1.0 and b == 1.0:
                results.append({"kind": None, "claim": claim})
            elif claimed in (0.0, 1.0):
                results.append({"kind": None, "claim": claim})
            else:
                results.append(_issue(
                    "wrong_mode", claim,
                    f"the mode is not {_fmt(claimed)}: "
                    "for a, b < 1 the Kumaraswamy "
                    "density is U-shaped and peaks "
                    "at both endpoints 0 and 1, "
                    "not in between"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, mode, claim, approx,
                "a Kumaraswamy density peaks at "
                "((a-1)/(a*b-1))^(1/a) only for "
                "a > 1 and b > 1; otherwise it "
                "peaks at an endpoint (0 for "
                "a <= 1, 1 for b <= 1)",
                [((a - 1.0) / (a * b - 1.0)
                  if a > 1.0 and b > 1.0 else None,
                  "(a-1)/(a*b-1) quoted as the "
                  "mode -- the 1/a root is "
                  "missing; the mode is "
                  "((a-1)/(a*b-1))^(1/a)"),
                 (_median(a, b),
                  "the median quoted as the mode -- "
                  "the half-mass point is not the "
                  "density peak"),
                 (_mean(a, b),
                  "the mean quoted as the mode -- "
                  "the mean is not where the "
                  "density peaks")])
    return results


def extract_kumaraswamy(content: str) -> list[dict]:
    """Stated Kumaraswamy-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_kumaraswamy(step.content)
        results.append({
            "step": step,
            "kumaraswamy_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def kumaraswamy(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong Kumaraswamy maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in KUMARASWAMY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "kumaraswamy_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["kumaraswamy_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["kumaraswamy_claims_checked"] += checked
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
                "kumaraswamy_claims_checked": checked,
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
        checked = agent["kumaraswamy_claims_checked"]
        by_agent.append({
            **agent, "kumaraswamy_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["kumaraswamy_error_rate"] is None,
        -(a["kumaraswamy_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_kumaraswamy_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_kumaraswamy_claims": steps_with_claims,
        "kumaraswamy_claims_checked": claims_checked,
        "kumaraswamy_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "kumaraswamy_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Kumaraswamy tail/point-"
            "probability, density, mean, "
            "variance, standard-deviation, "
            "median and mode claims in output "
            "steps are recomputed from a and "
            "b stated with them -- so a "
            "Kumaraswamy distribution with "
            "a = 2 and b = 3 has mode "
            "0.4472, median 0.4542, mean "
            "0.4571, variance 0.0410, sd "
            "0.2025, P(X <= 0.5) = 0.5781, "
            "f(0.5) = 1.6875, not the Beta "
            "mean a/(a+b) = 0.4 or median "
            "0.5; bounded support means an "
            "infinite mean/variance claim is "
            "always wrong. Conditional "
            "sentences are not parsed. The "
            "judge checks that numbers appear "
            "in evidence, never recomputes "
            "the 1-(1-x^a)^b CDF or asks "
            "whether this is Beta, so wrong "
            "Kumaraswamy maths passes judging "
            "whenever its numbers are "
            "grounded -- judge_passed=true "
            "on a worst step is exactly that "
            "case. Correct claims are "
            "counted, so the rate is null -- "
            "not zero -- when none was "
            "stated."),
    }
