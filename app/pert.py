"""PERT audit: the /6 variance is approximate.

A PERT variable is a scaled Beta on
[a, b] fixed by the optimistic a, most
likely m and pessimistic b: shape
alpha = 1 + 4(m-a)/(b-a),
beta = 1 + 4(b-m)/(b-a), so alpha + beta
= 6. The mean (a + 4m + b)/6 and mode m
are exact, but the textbook variance
((b-a)/6)^2 is only the classic PERT
approximation: the exact variance is
(b-a)^2 * alpha*beta / 252, which is
larger whenever alpha*beta > 7 -- for
a = 2, m = 5, b = 14 (alpha = 2,
beta = 4) it is 4.5714, sd 2.1381, not
4 and 2, and even symmetric a = 0,
m = 5, b = 10 gives 3.5714, not 2.7778.
The median is not m either (5.7657 in
the example, pulled toward the long
tail), the mean is not the triangular
(a+m+b)/3 = 7, and the CDF is the
regularized incomplete beta at
(x-a)/(b-a): P(X <= 6) = 0.5391, not
the uniform 1/3. "PERT distribution
with a = 2, m = 5 and b = 14, so the
variance is 4" passes judging whenever
4 is grounded. Bounded support also
means every moment exists: claiming an
infinite mean/variance is always wrong
here.

This audit extracts stated tail/point-
probability, density, mean, variance,
standard-deviation, median and mode
claims and recomputes them from a, m
and b stated in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(a >= b, m outside [a, b], probability
outside [0, 1], mean/median/mode
outside [a, b], variance above
(b-a)^2/4 or sd above (b-a)/2 -- the
maxima on [a, b] -- negative
variance/sd/density).
Correct claims are counted, so the rate
is null when none stated. Honest scope:
sentence must say "PERT distribution"
(or PERT-distributed) and state a, m
and b with the claim -- a bare
PERT(a, m, b) triple is not parsed and
conditional sentences are not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .beta import _cdf as _beta_cdf
from .beta import _density as _beta_density
from .beta import _median as _beta_median
from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

PERT_KINDS = (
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
    r"\bpert[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_A_RES = (
    re.compile(
        rf"\boptimistic\s+(?:estimate\s+)?a\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\ba\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_M_RES = (
    re.compile(
        rf"\bmost\s+likely\s+(?:estimate\s+)?m\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bm\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_B_RES = (
    re.compile(
        rf"\bpessimistic\s+(?:estimate\s+)?b\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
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


def _shapes(a, m, b):
    return (1.0 + 4.0 * (m - a) / (b - a),
            1.0 + 4.0 * (b - m) / (b - a))


def _cdf(x, a, m, b):
    alpha, beta = _shapes(a, m, b)
    return _beta_cdf((x - a) / (b - a), alpha, beta)


def _density(x, a, m, b):
    alpha, beta = _shapes(a, m, b)
    return _beta_density(
        (x - a) / (b - a), alpha, beta) / (b - a)


def _mean(a, m, b):
    return (a + 4.0 * m + b) / 6.0


def _variance(a, m, b):
    alpha, beta = _shapes(a, m, b)
    return (b - a) ** 2 * alpha * beta / 252.0


def _median(a, m, b):
    alpha, beta = _shapes(a, m, b)
    return a + (b - a) * _beta_median(alpha, beta)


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
    m_match = _first(_M_RES, sentence)
    b_match = _first(_B_RES, sentence)
    if a_match is None or m_match is None or b_match is None:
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
    m = _num(m_match.group("value"))
    b = _num(b_match.group("value"))
    if a >= b:
        return [_issue(
            "invalid_configuration", claim,
            f"a = {_fmt(a)}, b = {_fmt(b)} is "
            "impossible: a PERT variable lives "
            "on [a, b], so the optimistic a "
            "must be below the pessimistic b")]
    if not a <= m <= b:
        return [_issue(
            "invalid_configuration", claim,
            f"m = {_fmt(m)} is impossible: the "
            "most likely estimate lies between "
            f"the optimistic a = {_fmt(a)} and "
            f"the pessimistic b = {_fmt(b)}")]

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
            expected = _cdf(x, a, m, b)
        else:
            expected = 1.0 - _cdf(x, a, m, b)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        uniform = min(max((x - a) / (b - a), 0.0), 1.0)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"PERT distribution with a = "
            f"{_fmt(a)}, m = {_fmt(m)} and b = "
            f"{_fmt(b)}: P(X <= x) is the "
            "regularized incomplete beta at "
            "(x-a)/(b-a) with shapes "
            "1+4(m-a)/(b-a) and 1+4(b-m)/(b-a) "
            "(0 at and below a, 1 at and above b)",
            [(_density(x, a, m, b) if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (uniform if op != "=" else None,
              "the uniform CDF (x-a)/(b-a) quoted -- "
              "that is a flat density on [a, b]; the "
              "PERT density peaks at m, so mass "
              "concentrates near the most likely "
              "estimate"),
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
                f"{_fmt(_density(x, a, m, b))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, a, m, b), claim, approx,
            "a PERT density is the scaled Beta "
            "density on [a, b] with shapes "
            "1+4(m-a)/(b-a) and 1+4(b-m)/(b-a), "
            "peaking at m and 0 outside",
            [(_cdf(x, a, m, b),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (1.0 / (b - a),
              "1/(b-a) quoted as the density -- that "
              "is the flat uniform density on [a, b]; "
              "the PERT density varies with x and "
              "peaks at m")])
    # Bounded support: every moment exists, so an
    # infinite claim is always wrong.
    for match, kind, label, finite in (
            (mean_match, "wrong_mean", "mean",
             lambda: _mean(a, m, b)),
            (variance_match, "wrong_variance",
             "variance", lambda: _variance(a, m, b)),
            (sd_match, "wrong_standard_deviation",
             "standard deviation",
             lambda: math.sqrt(_variance(a, m, b)))):
        if match is None:
            continue
        if match.group("infinite"):
            results.append(_issue(
                kind, claim,
                f"the {label} is not infinite: a "
                "PERT variable lives on "
                f"[{_fmt(a)}, {_fmt(b)}], so every "
                f"moment exists and the {label} "
                f"equals {_fmt(finite())}"))
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if kind == "wrong_mean" and not a <= claimed <= b:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(claimed)} is "
                f"impossible: the support is "
                f"[{_fmt(a)}, {_fmt(b)}], so the "
                "mean lies inside it (here "
                f"{_fmt(finite())})"))
            continue
        if kind == "wrong_variance" and (
                claimed < 0
                or claimed > (b - a) ** 2 / 4.0):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(claimed)} is "
                "impossible: a variable on "
                f"[{_fmt(a)}, {_fmt(b)}] has "
                "variance between 0 and "
                f"{_fmt((b - a) ** 2 / 4.0)} "
                f"(here {_fmt(finite())})"))
            continue
        if kind == "wrong_standard_deviation" and (
                claimed < 0 or claimed > (b - a) / 2.0):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(claimed)} is impossible: a "
                f"variable on [{_fmt(a)}, "
                f"{_fmt(b)}] has sd between 0 and "
                f"{_fmt((b - a) / 2.0)} "
                f"(here {_fmt(finite())})"))
            continue
        workings = {
            "wrong_mean": (
                "a PERT mean is (a+4m+b)/6 -- the "
                "most likely estimate carries "
                "weight 4"),
            "wrong_variance": (
                "the exact PERT variance is "
                "(b-a)^2*alpha*beta/252 with "
                "alpha = 1+4(m-a)/(b-a) and "
                "beta = 1+4(b-m)/(b-a)"),
            "wrong_standard_deviation": (
                "the exact PERT sd is the square "
                "root of (b-a)^2*alpha*beta/252"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite(), claim, approx, workings,
            [((a + m + b) / 3.0
              if kind == "wrong_mean" else None,
              "(a+m+b)/3 quoted as the mean -- that "
              "is the triangular mean; PERT weights "
              "the most likely estimate 4x, giving "
              "(a+4m+b)/6"),
             (m if kind == "wrong_mean" else None,
              "the most likely estimate m quoted as "
              "the mean -- that is the mode; the "
              "mean (a+4m+b)/6 is pulled toward "
              "the longer tail"),
             ((a + b) / 2.0
              if kind == "wrong_mean" else None,
              "the midpoint (a+b)/2 quoted as the "
              "mean -- that ignores m entirely; "
              "the PERT mean is (a+4m+b)/6"),
             (((b - a) / 6.0) ** 2
              if kind == "wrong_variance" else None,
              "((b-a)/6)^2 quoted as the variance -- "
              "that is the classic PERT approximation, "
              "not the exact scaled-Beta variance "
              "(b-a)^2*alpha*beta/252"),
             ((a * a + m * m + b * b
               - a * m - a * b - m * b) / 18.0
              if kind == "wrong_variance" else None,
              "the triangular variance quoted -- "
              "that is a different distribution on "
              "the same three estimates"),
             ((b - a) / 6.0
              if kind == "wrong_standard_deviation"
              else None,
              "(b-a)/6 quoted as the sd -- that is "
              "the classic PERT approximation, not "
              "the exact scaled-Beta sd"),
             (math.sqrt(_variance(a, m, b))
              if kind == "wrong_variance" else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (_variance(a, m, b)
              if kind == "wrong_standard_deviation"
              else None,
              "the variance quoted as the "
              "standard deviation -- the sd is "
              "its square root")])
    if median_match is not None:
        raw = median_match.group("value")
        if not a <= _num(raw) <= b:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                f"impossible: the support is "
                f"[{_fmt(a)}, {_fmt(b)}], so the "
                "median lies inside it (here "
                f"{_fmt(_median(a, m, b))})"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, _median(a, m, b), claim, approx,
                "a PERT median is the scaled-Beta "
                "median on [a, b] -- between the "
                "mode m and the mean, pulled "
                "toward the longer tail",
                [(m,
                  "the most likely estimate m quoted "
                  "as the median -- that is the mode; "
                  "half the mass sits on the long-tail "
                  "side of it"),
                 (_mean(a, m, b),
                  "the mean (a+4m+b)/6 quoted as the "
                  "median -- the skew separates them; "
                  "the median sits between mode and "
                  "mean")])
    if mode_match is not None:
        raw = mode_match.group("value")
        if not a <= _num(raw) <= b:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(_num(raw))} is "
                f"impossible: the support is "
                f"[{_fmt(a)}, {_fmt(b)}], so the "
                "density peaks inside it (at "
                f"m = {_fmt(m)})"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, m, claim, approx,
                "a PERT mode is m, the most likely "
                "estimate -- the scaled-Beta shapes "
                "are built so the density peaks "
                "exactly there",
                [(_mean(a, m, b),
                  "the mean (a+4m+b)/6 quoted as the "
                  "mode -- the skew pulls the mean "
                  "off the peak at m"),
                 ((a + b) / 2.0,
                  "the midpoint (a+b)/2 quoted as "
                  "the mode -- that ignores m, where "
                  "the density actually peaks")])
    return results


def extract_pert(content: str) -> list[dict]:
    """Stated PERT-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_pert(step.content)
        results.append({
            "step": step,
            "pert_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def pert(traces, *,
         agent_name: str | None = None,
         tag: str | None = None,
         limit: int = 10) -> dict:
    """Audit output steps for wrong PERT maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in PERT_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "pert_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["pert_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["pert_claims_checked"] += checked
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
                "pert_claims_checked": checked,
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
        checked = agent["pert_claims_checked"]
        by_agent.append({
            **agent, "pert_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["pert_error_rate"] is None,
        -(a["pert_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_pert_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_pert_claims": steps_with_claims,
        "pert_claims_checked": claims_checked,
        "pert_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "pert_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated PERT tail/point-"
            "probability, density, mean, "
            "variance, standard-deviation, "
            "median and mode claims in output "
            "steps are recomputed from a, m "
            "and b stated with them -- so a "
            "PERT distribution with a = 2, "
            "m = 5 and b = 14 has mean 6, "
            "mode 5, median 5.7657, exact "
            "variance 4.5714, sd 2.1381, "
            "P(X <= 6) = 0.5391 and f(5) = "
            "0.1758, not the triangular mean "
            "7, the classic approximate "
            "variance ((b-a)/6)^2 = 4 or sd "
            "2, or a median at m; bounded "
            "support means an infinite "
            "mean/variance claim is always "
            "wrong. Conditional sentences are "
            "not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes the scaled-Beta CDF "
            "or asks whether ((b-a)/6)^2 is "
            "exact, so wrong PERT maths "
            "passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst "
            "step is exactly that case. "
            "Correct claims are counted, so "
            "the rate is null -- not zero -- "
            "when none was stated."),
    }
