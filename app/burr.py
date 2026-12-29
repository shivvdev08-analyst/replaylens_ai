"""Burr audit: the scale s is not mean/median/mode.

A Burr Type XII variable (shapes c > 0 and
k > 0, scale s > 0) lives on (0, infinity)
with CDF 1-(1+(x/s)^c)^-k. The scale s is
none of the usual summaries: P(X <= s) is
1-2^-k, which depends on k and is 0.5 only
for k = 1. The heavy polynomial tail also
means moments may not exist at all -- the
mean exists only for k > 1/c and the
variance only for k > 2/c. "Burr
distribution with c = 2, k = 2 and s = 2,
so the mean is 2" passes judging whenever
2 is grounded, even though the mode is
0.8944, the median 1.2872, the mean 1.5708,
the variance 1.5326, sd 1.2380,
P(X <= 2) = 0.75 and f(2) = 0.25, and
quoting that density as P(X = 2) confuses
a density with a point probability (always
0). Saying the mean/variance is infinite
or does not exist is counted correct
exactly when k is too small for it to
exist; claiming infinite when it exists
is flagged.

This audit extracts stated tail/point-
probability, density, mean, variance,
standard-deviation, median and mode claims
and recomputes them from c, k and s stated
in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(c/k/s <= 0, probability outside [0, 1],
negative variance/sd/density).
Correct claims are counted, so the rate is
null when none stated. Honest scope:
sentence must say "burr distribution" (or
Burr-distributed) and state c, k and the
scale s with the claim -- a bare
Burr(c, k, s) triple is not parsed and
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

BURR_KINDS = (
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
    r"\bburr[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
# Single-letter parameters need word boundaries:
# "\bc" cannot match inside "scale", and the
# scale pattern consumes "scale s =" / "scale ="
# before the bare "s =" fallback is tried.
_C_RES = (
    re.compile(
        rf"\bshape\s+c\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bc\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_K_RES = (
    re.compile(
        rf"\bshape\s+k\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bk\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_SCALE_RES = (
    re.compile(
        rf"\bscale(?:\s+parameter)?\s*(?:s\s*)?"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bs\s*(?:is|=|:)\s*(?P<value>{_NUM})",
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


def _cdf(x, c, k, s):
    if x <= 0:
        return 0.0
    return 1.0 - (1.0 + (x / s) ** c) ** -k


def _density(x, c, k, s):
    if x < 0:
        return 0.0
    if x == 0:
        if c > 1.0:
            return 0.0
        if c == 1.0:
            return k / s
        return math.inf
    return ((c * k / s) * (x / s) ** (c - 1.0)
            * (1.0 + (x / s) ** c) ** (-k - 1.0))


def _mode(c, k, s):
    if c <= 1.0:
        return 0.0
    return s * ((c - 1.0) / (c * k + 1.0)) ** (1.0 / c)


def _median(c, k, s):
    return s * (2.0 ** (1.0 / k) - 1.0) ** (1.0 / c)


def _mean(c, k, s):
    return (s * math.gamma(1.0 + 1.0 / c)
            * math.gamma(k - 1.0 / c) / math.gamma(k))


def _variance(c, k, s):
    second = (s * s * math.gamma(1.0 + 2.0 / c)
              * math.gamma(k - 2.0 / c) / math.gamma(k))
    return second - _mean(c, k, s) ** 2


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
    k_match = _first(_K_RES, sentence)
    scale_match = _first(_SCALE_RES, sentence)
    if (c_match is None or k_match is None
            or scale_match is None):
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
    k = _num(k_match.group("value"))
    s = _num(scale_match.group("value"))
    if c <= 0 or k <= 0 or s <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"c = {_fmt(c)}, k = {_fmt(k)}, "
            f"s = {_fmt(s)} is impossible: the "
            "Burr shapes c and k and the scale "
            "s must all be positive -- c and k "
            "set the shape and tail weight, s "
            "sets the scale on (0, infinity)")]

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
            expected = _cdf(x, c, k, s)
        else:
            expected = 1.0 - _cdf(x, c, k, s)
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
            f"Burr distribution with c = "
            f"{_fmt(c)}, k = {_fmt(k)} and "
            f"s = {_fmt(s)}: P(X <= x) = "
            "1-(1+(x/s)^c)^-k for x > 0 (0 at "
            "and below 0), so P(X <= s) = "
            "1-2^-k depends on k -- s is the "
            "scale, not the median",
            [(_density(x, c, k, s) if op == "="
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - s) <= 1e-9
              and op != "=" else None,
              "0.5 quoted at x = s -- P(X <= s) "
              "= 1-2^-k depends on k and is 0.5 "
              "only for k = 1; s is the scale, "
              "not the median"),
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
                + (f"{_fmt(_density(x, c, k, s))})"
                   if math.isfinite(_density(x, c, k, s))
                   else "unbounded)")))
            continue
        if not math.isfinite(_density(x, c, k, s)):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is not {_fmt(_num(raw))}: "
                "for c < 1 the Burr density is "
                "unbounded as x approaches 0, so "
                "no finite density holds there"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, c, k, s), claim, approx,
            "a Burr density is (c*k/s) * "
            "(x/s)^(c-1) * (1+(x/s)^c)^(-k-1) "
            "for x > 0, peaking at the mode "
            "s*((c-1)/(c*k+1))^(1/c) for c > 1, "
            "then falling as a power -- why "
            "small k has no mean",
            [(_cdf(x, c, k, s),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_density(_mode(c, k, s), c, k, s)
              if abs(x) < 1e-9 and c > 1.0 else None,
              "the peak density quoted at x = 0 -- "
              "the density at 0 is 0 for c > 1; "
              "it peaks at the mode")])
    # Mean exists iff k > 1/c; variance/sd iff k > 2/c.
    for match, kind, label, threshold, cond, finite in (
            (mean_match, "wrong_mean", "mean",
             1.0 / c, "1/c", lambda: _mean(c, k, s)),
            (variance_match, "wrong_variance",
             "variance", 2.0 / c, "2/c",
             lambda: _variance(c, k, s)),
            (sd_match, "wrong_standard_deviation",
             "standard deviation", 2.0 / c, "2/c",
             lambda: math.sqrt(_variance(c, k, s)))):
        if match is None:
            continue
        exists = k > threshold
        if match.group("infinite"):
            if exists:
                results.append(_issue(
                    kind, claim,
                    f"the {label} is not infinite: "
                    f"k = {_fmt(k)} > {cond} = "
                    f"{_fmt(threshold)}, so the "
                    f"{label} exists and equals "
                    f"{_fmt(finite())}"))
            else:
                results.append({"kind": None, "claim": claim})
            continue
        raw = match.group("value")
        if kind != "wrong_mean" and _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a {label} of {_fmt(_num(raw))} is "
                f"impossible: {label}s are never "
                "negative"))
            continue
        if not exists:
            detail = (
                f"the {label} is not {_fmt(_num(raw))}: "
                f"k = {_fmt(k)} <= {cond} = "
                f"{_fmt(threshold)}, so a Burr "
                f"distribution has no finite {label} "
                "-- the polynomial tail is too "
                f"heavy; quote the mode "
                f"{_fmt(_mode(c, k, s))} or the "
                f"median {_fmt(_median(c, k, s))} "
                "instead")
            if abs(_num(raw) - s) < 1e-9:
                detail += (
                    "; s quoted as the " + label +
                    " -- s is the scale, not this")
            elif (kind == "wrong_mean" and abs(
                    _num(raw) - _median(c, k, s)) < 1e-9):
                detail += (
                    "; the median quoted as the mean "
                    "-- the median always exists, "
                    "the mean here does not")
            results.append(_issue(kind, claim, detail))
            continue
        workings = {
            "wrong_mean": (
                "a Burr mean is s*Gamma(1+1/c)*"
                "Gamma(k-1/c)/Gamma(k) for "
                "k > 1/c -- s itself is only "
                "the scale"),
            "wrong_variance": (
                "a Burr variance is E[X^2] - "
                "mean^2 with E[X^2] = s^2*"
                "Gamma(1+2/c)*Gamma(k-2/c)/"
                "Gamma(k) for k > 2/c"),
            "wrong_standard_deviation": (
                "a Burr sd is the square root of "
                "E[X^2] - mean^2 with E[X^2] = "
                "s^2*Gamma(1+2/c)*Gamma(k-2/c)/"
                "Gamma(k) for k > 2/c"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite(), claim, approx, workings,
            [(s,
              f"s quoted as the {label} -- s is "
              "the scale, not this summary"),
             (s * s if kind == "wrong_variance"
              else None,
              "s^2 quoted as the variance -- "
              "squaring the scale is not the "
              "Burr variance"),
             (_median(c, k, s)
              if kind == "wrong_mean" else None,
              "the median quoted as the mean -- "
              "the median is s*(2^(1/k)-1)^(1/c), "
              "a different summary from the mean"),
             (_mode(c, k, s)
              if kind == "wrong_mean" else None,
              "the mode quoted as the mean -- "
              "the mode is where the density "
              "peaks, not the mean")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"),
            _median(c, k, s), claim, approx,
            "a Burr median is "
            "s*(2^(1/k)-1)^(1/c) (half the "
            "mass lies above it, and none at "
            "or below 0)",
            [(s,
              "s quoted as the median -- s is "
              "the scale; P(X <= s) = 1-2^-k "
              "is 0.5 only for k = 1"),
             (_mode(c, k, s),
              "the mode quoted as the median -- "
              "the density peak is not the "
              "half-mass point"),
             (_mean(c, k, s) if k > 1.0 / c else None,
              "the mean quoted as the median -- "
              "the mean and median are "
              "different summaries here")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), _mode(c, k, s),
            claim, approx,
            "a Burr density peaks at "
            "s*((c-1)/(c*k+1))^(1/c) for "
            "c > 1 (at 0 for c <= 1) -- s "
            "itself is only the scale",
            [(s,
              "s quoted as the mode -- s is "
              "the scale; the density peaks "
              "at s*((c-1)/(c*k+1))^(1/c) "
              "for c > 1"),
             (_median(c, k, s),
              "the median quoted as the mode -- "
              "the half-mass point is not the "
              "density peak"),
             (0.0,
              "0 quoted as the mode -- the "
              "support starts at 0 but the "
              "density there is 0 for c > 1")])
    return results


def extract_burr(content: str) -> list[dict]:
    """Stated Burr-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_burr(step.content)
        results.append({
            "step": step,
            "burr_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def burr(traces, *,
         agent_name: str | None = None,
         tag: str | None = None,
         limit: int = 10) -> dict:
    """Audit output steps for wrong Burr maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in BURR_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "burr_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["burr_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["burr_claims_checked"] += checked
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
                "burr_claims_checked": checked,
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
        checked = agent["burr_claims_checked"]
        by_agent.append({
            **agent, "burr_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["burr_error_rate"] is None,
        -(a["burr_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_burr_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_burr_claims": steps_with_claims,
        "burr_claims_checked": claims_checked,
        "burr_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "burr_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Burr tail/point-"
            "probability, density, mean, "
            "variance, standard-deviation, "
            "median and mode claims in output "
            "steps are recomputed from c, k "
            "and s stated with them -- so a "
            "Burr distribution with c = 2, "
            "k = 2 and s = 2 has mode "
            "0.8944, median 1.2872, mean "
            "1.5708, variance 1.5326, sd "
            "1.2380, P(X <= 2) = 0.75, "
            "f(2) = 0.25, not mean/median/"
            "mode s = 2 or P(X <= s) = 0.5; "
            "and for k <= 1/c there is no "
            "finite mean at all, for "
            "k <= 2/c no finite variance. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, "
            "never recomputes the "
            "1-(1+(x/s)^c)^-k CDF or asks "
            "whether a moment exists, so "
            "wrong Burr maths passes judging "
            "whenever its numbers are "
            "grounded -- judge_passed=true "
            "on a worst step is exactly that "
            "case. Correct claims are "
            "counted, so the rate is null -- "
            "not zero -- when none was "
            "stated."),
    }
