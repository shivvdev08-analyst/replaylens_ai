"""Levy audit: the mean does not exist.

A Levy variable (scale c > 0) is a first hitting
time of Brownian motion, living on (0, infinity)
with density sqrt(c/(2 pi)) exp(-c/(2x)) / x^(3/2).
That x^(-3/2) tail is so heavy that the mean is
infinite and the variance does not exist -- there
is no finite centre to quote, however natural
"mean = c" sounds. What does exist: mode c/3,
median about 2.1981c (no elementary closed form),
CDF erfc(sqrt(c/(2x))). "Levy distribution with
c = 3, so the mean is 3" passes judging whenever 3
is grounded, even though the mode is 1, the median
6.5943, P(X <= 3) = 0.3173 (not 0.5 -- c is
neither mean nor median), f(3) = 0.0807, and
quoting that density as P(X = 3) confuses a
density with a point probability (always 0).
Saying the mean/variance is infinite or does not
exist is counted correct; any finite number is
flagged.

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation,
median and mode claims and recomputes them from
the scale c stated in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(c <= 0, probability outside [0, 1], negative
variance/sd/density).
Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "levy distribution" (or Levy-distributed, the
accented spelling accepted) and state c (or the
scale) with the claim -- a bare Levy(c) is not
parsed and conditional sentences are not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

LEVY_KINDS = (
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
    r"\bl[ée]vy[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_C_RES = (
    re.compile(
        rf"\bscale(?:\s+parameter)?\s*(?:c\s*)?"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"(?-i:\bc\b)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})"),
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
# A finite mean/variance/sd is always wrong here;
# "infinite / does not exist / undefined" is right.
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


def _cdf(x, c):
    if x <= 0:
        return 0.0
    return math.erfc(math.sqrt(c / (2.0 * x)))


def _density(x, c):
    if x <= 0:
        return 0.0
    return (math.sqrt(c / (2.0 * math.pi))
            * math.exp(-c / (2.0 * x)) / x ** 1.5)


def _mode(c):
    return c / 3.0


def _median(c):
    lo, hi = 0.0, c
    while _cdf(hi, c) < 0.5:
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _cdf(mid, c) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    c_match = _first(_C_RES, sentence)
    if c_match is None:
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
    c = _num(c_match.group("value"))
    if c <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"c = {_fmt(c)} is impossible: the "
            "Levy scale must be positive -- it "
            "sets the mode c/3 and median "
            "2.1981c of a positive hitting time")]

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
            expected = _cdf(x, c)
        else:
            expected = 1.0 - _cdf(x, c)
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
            f"Levy distribution with c = {_fmt(c)}: "
            "P(X <= x) = erfc(sqrt(c/(2x))) for "
            "x > 0 (0 at and below 0 -- a hitting "
            "time is positive), so P(X <= c) is "
            "0.3173, not 0.5",
            [(_density(x, c) if op == "="
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - c) < 1e-9
              and op != "=" else None,
              "0.5 quoted at x = c -- c is the "
              "scale, not the median (2.1981c) "
              "and not a mean (none exists); "
              "only 31.73% of the mass lies "
              "below c"),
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
                "impossible: densities are never negative "
                f"(here {label} = "
                f"{_fmt(_density(x, c))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, c), claim, approx,
            "a Levy density is sqrt(c/(2 pi)) * "
            "exp(-c/(2x)) / x^(3/2) for x > 0 "
            "(0 at and below 0), peaking at "
            "the mode c/3, then falling as "
            "x^(-3/2) -- that slow fall is why "
            "no mean exists",
            [(_cdf(x, c),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_density(_mode(c), c)
              if abs(x) < 1e-9 else None,
              "the peak density quoted at x = 0 -- "
              "the density at 0 is 0; it peaks at "
              "the mode c/3")])
    for match, kind, label in (
            (mean_match, "wrong_mean", "mean"),
            (variance_match, "wrong_variance", "variance"),
            (sd_match, "wrong_standard_deviation",
             "standard deviation")):
        if match is None:
            continue
        if match.group("infinite"):
            results.append({"kind": None, "claim": claim})
            continue
        raw = match.group("value")
        if kind != "wrong_mean" and _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a {label} of {_fmt(_num(raw))} is "
                f"impossible: {label}s are never "
                "negative -- and for a Levy "
                "variable no finite value exists "
                "at all"))
            continue
        detail = (
            f"the {label} is not {_fmt(_num(raw))}: "
            f"a Levy distribution has no finite "
            f"{label} -- the density falls as "
            "x^(-3/2), so the tail integral for "
            "the mean diverges and the variance "
            "does not exist either; quote the "
            f"mode c/3 = {_fmt(_mode(c))} or the "
            f"median 2.1981c = {_fmt(_median(c))} "
            "instead")
        if abs(_num(raw) - c) < 1e-9:
            detail += (
                "; c quoted as the " + label +
                " -- c is only the scale")
        elif kind == "wrong_variance" and abs(
                _num(raw) - c * c) < 1e-9:
            detail += (
                "; c^2 quoted as the variance -- "
                "squaring the scale does not "
                "create a variance that exists")
        results.append(_issue(kind, claim, detail))
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"),
            _median(c), claim, approx,
            "a Levy median is about 2.1981c "
            "(no elementary closed form; half "
            "the mass lies above it, and none "
            "at or below 0)",
            [(c,
              "c quoted as the median -- c is "
              "the scale; only 31.73% of the "
              "mass lies below it, so the "
              "median sits well above c"),
             (_mode(c),
              "the mode quoted as the median -- "
              "mode c/3 < c < median 2.1981c "
              "here")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), _mode(c),
            claim, approx,
            "a Levy density peaks at c/3 -- "
            "the likeliest hitting time is a "
            "third of the scale, far left of "
            "the median, because the heavy "
            "tail drags the mass right",
            [(c,
              "c quoted as the mode -- c is "
              "the scale; the density peaks "
              "at c/3"),
             (_median(c),
              "the median quoted as the mode -- "
              "mode c/3 < median 2.1981c here"),
             (0.0,
              "0 quoted as the mode -- the "
              "support starts at 0 but the "
              "density there is 0; it peaks at "
              "c/3")])
    return results


def extract_levy(content: str) -> list[dict]:
    """Stated Levy-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_levy(step.content)
        results.append({
            "step": step,
            "levy_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def levy(traces, *,
                     agent_name: str | None = None,
                     tag: str | None = None,
                     limit: int = 10) -> dict:
    """Audit output steps for wrong levy maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in LEVY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "levy_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "levy_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["levy_claims_checked"] \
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
                "levy_claims_checked": checked,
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
        checked = agent["levy_claims_checked"]
        by_agent.append({
            **agent, "levy_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["levy_error_rate"] is None,
        -(a["levy_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_levy_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_levy_claims":
            steps_with_claims,
        "levy_claims_checked": claims_checked,
        "levy_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "levy_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Levy tail/point-probability, "
            "density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from the scale c stated with them "
            "-- so a Levy distribution with "
            "c = 3 has mode c/3 = 1, median "
            "2.1981c = 6.5943, P(X <= 3) = "
            "0.3173, f(3) = 0.0807, and no "
            "finite mean or variance at all "
            "(the x^-3/2 tail is too heavy), "
            "not median/mode/mean c = 3, "
            "P(X <= c) = 0.5, or variance "
            "c^2 = 9. Conditional sentences "
            "are not parsed. The judge checks "
            "that numbers appear in evidence, "
            "never recomputes the erfc CDF or "
            "asks whether a mean exists, so "
            "wrong Levy maths passes judging "
            "whenever its numbers are grounded "
            "-- judge_passed=true on a worst "
            "step is exactly that case. Correct "
            "claims are counted, so the rate is "
            "null -- not zero -- when none was "
            "stated."),
    }
