"""Dagum audit: the scale b is not mean/median/mode.

A Dagum variable (shapes p > 0 and a > 0,
scale b > 0) lives on (0, infinity) with
CDF (1+(x/b)^-a)^-p -- the inverse Burr,
used for income/size distributions. The
scale b is none of the usual summaries:
P(X <= b) is 2^-p, which is 0.5 only for
p = 1 (where Dagum collapses to the
log-logistic and b really is the median).
The heavy polynomial tail also means
moments may not exist at all -- the mean
exists only for a > 1 and the variance
only for a > 2, whatever p is. "Dagum
distribution with p = 2, a = 3 and b = 2,
so the mean is 2" passes judging whenever
2 is grounded, even though the mode is
2.1544, the median 2.6830, the mean
3.2245, the variance 5.7251, sd 2.3927,
P(X <= 2) = 0.25 and f(2) = 0.375, and
quoting that density as P(X = 2) confuses
a density with a point probability (always
0). Saying the mean/variance is infinite
or does not exist is counted correct
exactly when a is too small for it to
exist; claiming infinite when it exists
is flagged.

This audit extracts stated tail/point-
probability, density, mean, variance,
standard-deviation, median and mode claims
and recomputes them from p, a and b stated
in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(p/a/b <= 0, probability outside [0, 1],
negative variance/sd/density).
Correct claims are counted, so the rate is
null when none stated. Honest scope:
sentence must say "dagum distribution" (or
Dagum-distributed) and state p, a and the
scale b with the claim -- a bare
Dagum(p, a, b) triple is not parsed and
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

DAGUM_KINDS = (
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
    r"\bdagum[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
# Single-letter parameters need word boundaries:
# "\bp" cannot match inside "shape", and the
# scale pattern consumes "scale b =" / "scale ="
# before the bare "b =" fallback is tried.
_P_RES = (
    re.compile(
        rf"\bshape\s+p\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bp\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_A_RES = (
    re.compile(
        rf"\bshape\s+a\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\ba\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_SCALE_RES = (
    re.compile(
        rf"\bscale(?:\s+parameter)?\s*(?:b\s*)?"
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


def _cdf(x, p, a, b):
    if x <= 0:
        return 0.0
    return (1.0 + (x / b) ** -a) ** -p


def _density(x, p, a, b):
    if x < 0:
        return 0.0
    if x == 0:
        if a * p > 1.0:
            return 0.0
        if a * p == 1.0:
            return 1.0 / b
        return math.inf
    return (a * p * x ** (a * p - 1.0) / b ** (a * p)
            * (1.0 + (x / b) ** a) ** (-p - 1.0))


def _mode(p, a, b):
    if a * p <= 1.0:
        return 0.0
    return b * ((a * p - 1.0) / (a + 1.0)) ** (1.0 / a)


def _median(p, a, b):
    return b * (2.0 ** (1.0 / p) - 1.0) ** (-1.0 / a)


def _mean(p, a, b):
    return (b * math.gamma(p + 1.0 / a)
            * math.gamma(1.0 - 1.0 / a) / math.gamma(p))


def _variance(p, a, b):
    second = (b * b * math.gamma(p + 2.0 / a)
              * math.gamma(1.0 - 2.0 / a) / math.gamma(p))
    return second - _mean(p, a, b) ** 2


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    p_match = _first(_P_RES, sentence)
    a_match = _first(_A_RES, sentence)
    scale_match = _first(_SCALE_RES, sentence)
    if (p_match is None or a_match is None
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
    p = _num(p_match.group("value"))
    a = _num(a_match.group("value"))
    b = _num(scale_match.group("value"))
    if p <= 0 or a <= 0 or b <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"p = {_fmt(p)}, a = {_fmt(a)}, "
            f"b = {_fmt(b)} is impossible: the "
            "Dagum shapes p and a and the scale "
            "b must all be positive -- p and a "
            "set the shape and tail weight, b "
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
            expected = _cdf(x, p, a, b)
        else:
            expected = 1.0 - _cdf(x, p, a, b)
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
            f"Dagum distribution with p = "
            f"{_fmt(p)}, a = {_fmt(a)} and "
            f"b = {_fmt(b)}: P(X <= x) = "
            "(1+(x/b)^-a)^-p for x > 0 (0 at "
            "and below 0), so P(X <= b) = "
            "2^-p depends on p -- b is the "
            "scale, not the median (that is "
            "only the p = 1 log-logistic case)",
            [(_density(x, p, a, b) if op == "="
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - b) <= 1e-9
              and op != "=" else None,
              "0.5 quoted at x = b -- P(X <= b) "
              "= 2^-p depends on p and is 0.5 "
              "only for p = 1; b is the scale, "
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
                + (f"{_fmt(_density(x, p, a, b))})"
                   if math.isfinite(_density(x, p, a, b))
                   else "unbounded)")))
            continue
        if not math.isfinite(_density(x, p, a, b)):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is not {_fmt(_num(raw))}: "
                "for a*p < 1 the Dagum density is "
                "unbounded as x approaches 0, so "
                "no finite density holds there"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, p, a, b), claim, approx,
            "a Dagum density is a*p*x^(a*p-1) / "
            "b^(a*p) * (1+(x/b)^a)^(-p-1) "
            "for x > 0, peaking at the mode "
            "b*((a*p-1)/(a+1))^(1/a) for "
            "a*p > 1, then falling as a power "
            "-- why a <= 1 has no mean",
            [(_cdf(x, p, a, b),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_density(_mode(p, a, b), p, a, b)
              if abs(x) < 1e-9 and a * p > 1.0 else None,
              "the peak density quoted at x = 0 -- "
              "the density at 0 is 0 for a*p > 1; "
              "it peaks at the mode")])
    # Mean exists iff a > 1; variance/sd iff a > 2.
    for match, kind, label, threshold, finite in (
            (mean_match, "wrong_mean", "mean",
             1.0, lambda: _mean(p, a, b)),
            (variance_match, "wrong_variance",
             "variance", 2.0,
             lambda: _variance(p, a, b)),
            (sd_match, "wrong_standard_deviation",
             "standard deviation", 2.0,
             lambda: math.sqrt(_variance(p, a, b)))):
        if match is None:
            continue
        exists = a > threshold
        if match.group("infinite"):
            if exists:
                results.append(_issue(
                    kind, claim,
                    f"the {label} is not infinite: "
                    f"a = {_fmt(a)} > "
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
                f"a = {_fmt(a)} <= "
                f"{_fmt(threshold)}, so a Dagum "
                f"distribution has no finite {label} "
                "-- the polynomial tail is too "
                f"heavy; quote the mode "
                f"{_fmt(_mode(p, a, b))} or the "
                f"median {_fmt(_median(p, a, b))} "
                "instead")
            if abs(_num(raw) - b) < 1e-9:
                detail += (
                    "; b quoted as the " + label +
                    " -- b is the scale, not this")
            elif (kind == "wrong_mean" and abs(
                    _num(raw) - _median(p, a, b)) < 1e-9):
                detail += (
                    "; the median quoted as the mean "
                    "-- the median always exists, "
                    "the mean here does not")
            results.append(_issue(kind, claim, detail))
            continue
        workings = {
            "wrong_mean": (
                "a Dagum mean is b*Gamma(p+1/a)*"
                "Gamma(1-1/a)/Gamma(p) for "
                "a > 1 -- b itself is only "
                "the scale"),
            "wrong_variance": (
                "a Dagum variance is E[X^2] - "
                "mean^2 with E[X^2] = b^2*"
                "Gamma(p+2/a)*Gamma(1-2/a)/"
                "Gamma(p) for a > 2"),
            "wrong_standard_deviation": (
                "a Dagum sd is the square root of "
                "E[X^2] - mean^2 with E[X^2] = "
                "b^2*Gamma(p+2/a)*Gamma(1-2/a)/"
                "Gamma(p) for a > 2"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite(), claim, approx, workings,
            [(b,
              f"b quoted as the {label} -- b is "
              "the scale, not this summary"),
             (b * b if kind == "wrong_variance"
              else None,
              "b^2 quoted as the variance -- "
              "squaring the scale is not the "
              "Dagum variance"),
             (_median(p, a, b)
              if kind == "wrong_mean" else None,
              "the median quoted as the mean -- "
              "the median is b*(2^(1/p)-1)^(-1/a), "
              "a different summary from the mean"),
             (_mode(p, a, b)
              if kind == "wrong_mean" else None,
              "the mode quoted as the mean -- "
              "the mode is where the density "
              "peaks, not the mean")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"),
            _median(p, a, b), claim, approx,
            "a Dagum median is "
            "b*(2^(1/p)-1)^(-1/a) (half the "
            "mass lies above it, and none at "
            "or below 0)",
            [(b,
              "b quoted as the median -- b is "
              "the scale; P(X <= b) = 2^-p "
              "is 0.5 only for p = 1"),
             (_mode(p, a, b),
              "the mode quoted as the median -- "
              "the density peak is not the "
              "half-mass point"),
             (_mean(p, a, b) if a > 1.0 else None,
              "the mean quoted as the median -- "
              "the mean and median are "
              "different summaries here")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), _mode(p, a, b),
            claim, approx,
            "a Dagum density peaks at "
            "b*((a*p-1)/(a+1))^(1/a) for "
            "a*p > 1 (at 0 for a*p <= 1) -- b "
            "itself is only the scale",
            [(b,
              "b quoted as the mode -- b is "
              "the scale; the density peaks "
              "at b*((a*p-1)/(a+1))^(1/a) "
              "for a*p > 1"),
             (_median(p, a, b),
              "the median quoted as the mode -- "
              "the half-mass point is not the "
              "density peak"),
             (0.0,
              "0 quoted as the mode -- the "
              "support starts at 0 but the "
              "density there is 0 for a*p > 1")])
    return results


def extract_dagum(content: str) -> list[dict]:
    """Stated Dagum-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_dagum(step.content)
        results.append({
            "step": step,
            "dagum_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def dagum(traces, *,
          agent_name: str | None = None,
          tag: str | None = None,
          limit: int = 10) -> dict:
    """Audit output steps for wrong Dagum maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in DAGUM_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "dagum_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["dagum_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["dagum_claims_checked"] += checked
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
                "dagum_claims_checked": checked,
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
        checked = agent["dagum_claims_checked"]
        by_agent.append({
            **agent, "dagum_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["dagum_error_rate"] is None,
        -(a["dagum_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_dagum_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_dagum_claims": steps_with_claims,
        "dagum_claims_checked": claims_checked,
        "dagum_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "dagum_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Dagum tail/point-"
            "probability, density, mean, "
            "variance, standard-deviation, "
            "median and mode claims in output "
            "steps are recomputed from p, a "
            "and b stated with them -- so a "
            "Dagum distribution with p = 2, "
            "a = 3 and b = 2 has mode "
            "2.1544, median 2.6830, mean "
            "3.2245, variance 5.7251, sd "
            "2.3927, P(X <= 2) = 0.25, "
            "f(2) = 0.375, not mean/median/"
            "mode b = 2 or P(X <= b) = 0.5; "
            "and for a <= 1 there is no "
            "finite mean at all, for "
            "a <= 2 no finite variance. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, "
            "never recomputes the "
            "(1+(x/b)^-a)^-p CDF or asks "
            "whether a moment exists, so "
            "wrong Dagum maths passes judging "
            "whenever its numbers are "
            "grounded -- judge_passed=true "
            "on a worst step is exactly that "
            "case. Correct claims are "
            "counted, so the rate is null -- "
            "not zero -- when none was "
            "stated."),
    }
