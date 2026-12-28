"""F-distribution audit: mean is d2/(d2-2), not 1.

An F variable with numerator degrees of freedom
d1 and denominator degrees of freedom d2 is a
ratio of scaled chi-squares, so it lives on
x >= 0 and is right-skewed. The mean is
d2/(d2-2) > 1 for d2 > 2 (it depends only on
d2, never on d1; infinite for d2 <= 2), the
variance is 2 d2^2 (d1+d2-2) /
(d1 (d2-2)^2 (d2-4)) for d2 > 4, the mode is
((d1-2)/d1) (d2/(d2+2)) for d1 > 2 (else 0),
and the median has no closed form -- it is 1
only when d1 = d2. "F distribution with
d1 = 5, d2 = 10, so the mean is 1.0" passes
judging whenever 1 is grounded, even though
the mean is 1.25, the variance 1.3542, the
sd 1.1637, the median 0.9319, the mode 0.5,
P(X <= 1) = 0.5349 (not 0.5) and f(1) =
0.4955; quoting that density as P(X = 1)
confuses a density with a point probability
(always 0), and any mass below 0 is invented.

This audit extracts stated tail/point-
probability, density, mean, variance,
standard-deviation, median and mode claims
(numeric, or undefined/infinite) and recomputes
them from d1 and d2 stated in the same
sentence. The CDF is the regularised incomplete
beta I_{d1 x/(d1 x+d2)}(d1/2, d2/2); the median
is found by bisection on that CDF (stdlib only).

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(d1/d2 <= 0, probability outside [0, 1],
negative variance/sd/density/median/mode).

Correct claims are counted, so the error rate
is null when none stated. Honest scope: sentence
must say "F distribution" (etc.) and state both
d1 and d2 with the claim -- a bare F(5, 10) pair
is not parsed, because F also names a test
statistic, and noncentral forms are not
distinguished; conditional sentences are not
parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType
from .student_t import _betainc

F_DISTRIBUTION_KINDS = (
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
    r"memoryless|given\s+that|conditional|noncentral",
    re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bF[-\s]*(?:distribution|distributed)\b",
    re.IGNORECASE)
_PAIR_RE = re.compile(
    rf"\bF\(\s*(?P<d1>{_NUM})\s*,\s*(?P<d2>{_NUM})\s*\)",
    re.IGNORECASE)


def _param_res(names):
    alt = "|".join(names)
    return (
        re.compile(
            rf"(?:{alt})\s*(?:is|=|:)\s*(?P<value>{_NUM})",
            re.IGNORECASE),
        re.compile(
            rf"(?P<value>{_NUM})\s+(?:{alt})\b",
            re.IGNORECASE),
    )


_D1_RES = _param_res((
    r"d1", r"df1", r"ν1", r"nu1",
    r"numerator\s+degrees\s+of\s+freedom"))
_D2_RES = _param_res((
    r"d2", r"df2", r"ν2", r"nu2",
    r"denominator\s+degrees\s+of\s+freedom"))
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


def _cdf(x, d1, d2):
    if x <= 0:
        return 0.0
    return _betainc(d1 / 2.0, d2 / 2.0,
                    d1 * x / (d1 * x + d2))


def _density(x, d1, d2):
    if x < 0:
        return 0.0
    if x == 0:
        if d1 > 2:
            return 0.0
        if d1 < 2:
            return math.inf
        return math.exp(
            math.lgamma((d1 + d2) / 2.0)
            - math.lgamma(d1 / 2.0)
            - math.lgamma(d2 / 2.0)
            + (d1 / 2.0) * math.log(d1 / d2))
    return math.exp(
        math.lgamma((d1 + d2) / 2.0)
        - math.lgamma(d1 / 2.0)
        - math.lgamma(d2 / 2.0)
        + (d1 / 2.0) * math.log(d1 / d2)
        + (d1 / 2.0 - 1.0) * math.log(x)
        - ((d1 + d2) / 2.0)
        * math.log1p(d1 * x / d2))


def _mean(d2):
    return d2 / (d2 - 2.0)


def _variance(d1, d2):
    return (2.0 * d2 * d2 * (d1 + d2 - 2.0)
            / (d1 * (d2 - 2.0) ** 2 * (d2 - 4.0)))


def _mode(d1, d2):
    if d1 <= 2:
        return 0.0
    return ((d1 - 2.0) / d1) * (d2 / (d2 + 2.0))


def _median(d1, d2):
    lo, hi = 0.0, 1.0
    while _cdf(hi, d1, d2) < 0.5:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _cdf(mid, d1, d2) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _moment_state(what, d1, d2):
    """(state, value): finite/infinite/undefined."""
    if what == "mean":
        return (("finite", _mean(d2)) if d2 > 2
                else ("infinite", None))
    if d2 > 4:
        var = _variance(d1, d2)
        return ("finite", var if what == "variance"
                else math.sqrt(var))
    if d2 > 2:
        return ("infinite", None)
    return ("undefined", None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    pair = _PAIR_RE.search(sentence)
    d1_match = _first(_D1_RES, sentence)
    d2_match = _first(_D2_RES, sentence)
    if pair is not None and d1_match is None:
        d1 = _num(pair.group("d1"))
        d2 = _num(pair.group("d2"))
    elif d1_match is not None and d2_match is not None:
        d1 = _num(d1_match.group("value"))
        d2 = _num(d2_match.group("value"))
    else:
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
    if d1 <= 0 or d2 <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"d1 = {_fmt(d1)}, d2 = {_fmt(d2)} is "
            "impossible: both degrees of freedom "
            "must be positive")]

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
            expected = _cdf(x, d1, d2)
        else:
            expected = 1.0 - _cdf(x, d1, d2)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        dens = _density(x, d1, d2)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"F distribution with d1 = {_fmt(d1)}, "
            f"d2 = {_fmt(d2)}: a ratio of scaled "
            "chi-squares on x >= 0, right-skewed, "
            "so P(X <= 1) = 0.5349 at d1 = 5, "
            "d2 = 10 -- 0.5 only when d1 = d2 -- "
            "and no mass lies below 0",
            [(dens if op == "=" and math.isfinite(dens)
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if op in ("<=", "≤", "<") and x == 1
              and d1 != d2 else None,
              "0.5 quoted as P(X <= 1) -- the median "
              "is 1 only when d1 = d2; here the "
              "median is "
              f"{_fmt(_median(d1, d2))}"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x")],
            percent="%" in raw)
    for m in density_matches:
        x, raw = _num(m.group("x")), m.group("value")
        label = f"the density f({_fmt(x)})"
        expected = _density(x, d1, d2)
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a density of {_fmt(_num(raw))} is "
                "impossible: densities are never "
                "negative"))
            continue
        if math.isinf(expected):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is unbounded, not "
                f"{_fmt(_num(raw))} (d1 = {_fmt(d1)} "
                "< 2, so the density diverges as "
                "x approaches 0)"))
            continue
        _check(
            results, "wrong_density", label, raw,
            expected, claim, approx,
            "an F density is proportional to "
            "x^(d1/2-1) (1 + d1 x/d2)^(-(d1+d2)/2) "
            "on x >= 0, peaking at the mode "
            "((d1-2)/d1)(d2/(d2+2)) for d1 > 2",
            [(_cdf(x, d1, d2),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x")])
    for what, match, kind in (
            ("mean", mean_match, "wrong_mean"),
            ("variance", variance_match, "wrong_variance"),
            ("standard deviation", sd_match,
             "wrong_standard_deviation")):
        if match is None:
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if what != "mean" and claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a {what} of {_fmt(claimed)} is "
                f"impossible: {what}s are never "
                "negative"))
            continue
        state, value = _moment_state(what, d1, d2)
        if state != "finite":
            detail = (
                f"the {what} is {state}, not "
                f"{_fmt(claimed)} (d2 = {_fmt(d2)}: "
                "the mean d2/(d2-2) exists only for "
                "d2 > 2 and the variance only for "
                "d2 > 4)")
            if claimed == 1.0 and what == "mean":
                detail += (
                    "; that is 1, the limit as d2 "
                    "grows, quoted for an F variable "
                    "whose mean is larger -- and here "
                    "not even finite")
            results.append(_issue(kind, claim, detail))
            continue
        traps = []
        if what == "mean":
            workings = (
                "an F mean is d2/(d2-2) for d2 > 2: "
                "always above 1, depending only on "
                "the denominator degrees of freedom")
            traps = [(1.0,
                      "1 quoted as the mean -- that is "
                      "only the limit as d2 grows; the "
                      "right-skewed ratio has mean "
                      "d2/(d2-2) > 1"),
                     (_mean(d1) if d1 > 2 else None,
                      "d1/(d1-2) quoted as the mean -- "
                      "d1 and d2 are swapped; the mean "
                      "depends only on d2"),
                     (_median(d1, d2),
                      "the median quoted as the mean -- "
                      "the right tail pulls the mean "
                      "above the median"),
                     (_mode(d1, d2),
                      "the mode quoted as the mean -- "
                      "the peak sits below the median, "
                      "which sits below the mean")]
        elif what == "variance":
            workings = (
                "an F variance is 2 d2^2 (d1+d2-2) / "
                "(d1 (d2-2)^2 (d2-4)) for d2 > 4")
            traps = [(math.sqrt(value),
                      "the sd quoted as the variance -- "
                      "square it")]
        else:
            workings = (
                "an F sd is the square root of "
                "2 d2^2 (d1+d2-2) / "
                "(d1 (d2-2)^2 (d2-4)) for d2 > 4")
            traps = [(value * value,
                      "the variance quoted as the sd -- "
                      "take its square root")]
        _check(results, kind, f"the {what}", raw, value,
               claim, approx, workings, traps)
    for m in undefined_matches:
        what = " ".join(m.group("what").lower().split())
        word = " ".join(m.group("word").lower().split())
        kind = {"mean": "wrong_mean",
                "variance": "wrong_variance",
                "standard deviation":
                    "wrong_standard_deviation"}[what]
        state, value = _moment_state(what, d1, d2)
        claimed_state = ("infinite" if word == "infinite"
                         else "undefined")
        if claimed_state == state:
            results.append({"kind": None, "claim": claim})
        elif state == "finite":
            results.append(_issue(
                kind, claim,
                f"the {what} is {_fmt(value)}, not "
                f"{claimed_state} (d2 = {_fmt(d2)}: "
                "the mean exists for d2 > 2 and the "
                "variance for d2 > 4)"))
        else:
            results.append(_issue(
                kind, claim,
                f"the {what} is {state}, not "
                f"{claimed_state} (d2 = {_fmt(d2)}: "
                "infinite mean for d2 <= 2, infinite "
                "variance for 2 < d2 <= 4, undefined "
                "variance for d2 <= 2 -- the words "
                "are not interchangeable)"))
    if median_match is not None:
        raw = median_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                "impossible: an F variable is never "
                "negative"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, _median(d1, d2), claim, approx,
                "an F median has no closed form and "
                "is 1 only when d1 = d2; it sits "
                "between the mode and the mean",
                [(1.0 if d1 != d2 else None,
                  "1 quoted as the median -- that "
                  "holds only when d1 = d2"),
                 (_mode(d1, d2),
                  "the mode quoted as the median -- "
                  "the peak sits below the median"),
                 (_mean(d2) if d2 > 2 else None,
                  "the mean d2/(d2-2) quoted as the "
                  "median -- the right tail pulls "
                  "the mean above the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(_num(raw))} is "
                "impossible: an F variable is never "
                "negative"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, _mode(d1, d2), claim, approx,
                "an F mode is ((d1-2)/d1)(d2/(d2+2)) "
                "for d1 > 2, else 0 -- always below "
                "1, below the median",
                [(1.0,
                  "1 quoted as the mode -- the peak "
                  "sits below 1; 1 is neither the "
                  "mode nor (unless d1 = d2) the "
                  "median"),
                 (_median(d1, d2),
                  "the median quoted as the mode -- "
                  "the peak sits below the median")])
    return results


def extract_f_distribution(content: str) -> list[dict]:
    """Stated F-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_f_distribution(step.content)
        results.append({
            "step": step,
            "f_distribution_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def f_distribution(traces, *,
                   agent_name: str | None = None,
                   tag: str | None = None,
                   limit: int = 10) -> dict:
    """Audit output steps for wrong F-distribution maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in F_DISTRIBUTION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "f_distribution_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "f_distribution_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["f_distribution_claims_checked"] \
                    += checked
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
                "f_distribution_claims_checked": checked,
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
        checked = agent["f_distribution_claims_checked"]
        by_agent.append({
            **agent, "f_distribution_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["f_distribution_error_rate"] is None,
        -(a["f_distribution_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_f_distribution_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_f_distribution_claims": steps_with_claims,
        "f_distribution_claims_checked": claims_checked,
        "f_distribution_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "f_distribution_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated F-distribution tail/point-"
            "probability, density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from d1 and d2 stated with them -- so "
            "an F distribution with d1 = 5, d2 = 10 "
            "has mean d2/(d2-2) = 1.25, variance "
            "1.3542, sd 1.1637, median 0.9319, "
            "mode 0.5, P(X <= 1) = 0.5349 and "
            "f(1) = 0.4955, not mean 1.0 or "
            "P(X <= 1) = 0.5 (1 is only the "
            "large-d2 mean limit; the median is 1 "
            "only when d1 = d2). The mean exists "
            "only for d2 > 2 and the variance only "
            "for d2 > 4, and no mass lies below 0. "
            "A bare F(5, 10) pair is not parsed, "
            "because F also names a test statistic, "
            "and noncentral forms are not "
            "distinguished; conditional sentences "
            "are not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes d2/(d2-2) or the F CDF, "
            "so wrong F-distribution maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on a "
            "worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when "
            "none was stated."),
    }
