"""Log-logistic (Fisk) audit: alpha is the median, not the mean.

A log-logistic variable (scale alpha > 0, shape
beta > 0) lives on (0, infinity) with CDF
1/(1+(x/alpha)^-beta). Alpha is exactly the
median -- P(X <= alpha) = 0.5 -- but the heavy
polynomial tail pulls the mean above it:
alpha*(pi/beta)/sin(pi/beta), existing only for
beta > 1, and the variance only for beta > 2.
"Log-logistic distribution with alpha = 2 and
beta = 3, so the mean is 2" passes judging
whenever 2 is grounded, even though the mode is
1.5874, the median 2, the mean 2.4184, the
variance 3.8249, sd 1.9557, P(X <= 2) = 0.5 and
f(2) = 0.375, and quoting that density as
P(X = 2) confuses a density with a point
probability (always 0). Saying the mean/variance
is infinite or does not exist is counted correct
exactly when beta is too small for it to exist.

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation,
median and mode claims and recomputes them from
alpha and beta stated in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(alpha/beta <= 0, probability outside [0, 1],
negative variance/sd/density).
Correct claims are counted, so the rate is
null when none stated. Honest scope: sentence must
say "log-logistic distribution" (or Fisk
distribution / log-logistic-distributed) and state
alpha (or the scale) and beta (or the shape) with
the claim -- a bare LogLogistic(alpha, beta) pair
is not parsed and conditional sentences are not
parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

LOG_LOGISTIC_KINDS = (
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
    r"\b(?:log[-\s]*logistic|fisk)[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_ALPHA_RES = (
    re.compile(
        rf"\bscale(?:\s+parameter)?\s*(?:alpha\s*)?"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\balpha\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_S_RES = (
    re.compile(
        rf"\bshape(?:\s+parameter)?\s*(?:beta\s*)?"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bbeta\s*(?:is|=|:)\s*(?P<value>{_NUM})",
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


def _cdf(x, alpha, s):
    if x <= 0:
        return 0.0
    return 1.0 / (1.0 + (x / alpha) ** -s)


def _density(x, alpha, s):
    if x <= 0:
        return 0.0
    return ((s / alpha) * (x / alpha) ** (s - 1.0)
            / (1.0 + (x / alpha) ** s) ** 2)


def _mode(alpha, s):
    if s <= 1.0:
        return 0.0
    return alpha * ((s - 1.0) / (s + 1.0)) ** (1.0 / s)


def _median(alpha, s):
    return alpha


def _mean(alpha, s):
    return alpha * (math.pi / s) / math.sin(math.pi / s)


def _variance(alpha, s):
    return alpha * alpha * (
        (2.0 * math.pi / s) / math.sin(2.0 * math.pi / s)
        - ((math.pi / s) / math.sin(math.pi / s)) ** 2)


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    alpha_match = _first(_ALPHA_RES, sentence)
    s_match = _first(_S_RES, sentence)
    if alpha_match is None or s_match is None:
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
    alpha = _num(alpha_match.group("value"))
    s = _num(s_match.group("value"))
    if alpha <= 0 or s <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"alpha = {_fmt(alpha)}, beta = {_fmt(s)} "
            "is impossible: the log-logistic scale and "
            "shape must both be positive -- alpha "
            "is the median scale and beta sets "
            "how heavy the polynomial tail is")]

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
            expected = _cdf(x, alpha, s)
        else:
            expected = 1.0 - _cdf(x, alpha, s)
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
            f"log-logistic distribution with alpha = "
            f"{_fmt(alpha)} and beta = {_fmt(s)}: "
            "P(X <= x) = 1/(1+(x/alpha)^-beta) for "
            "x > 0 (0 at and below 0), so "
            "P(X <= alpha) is exactly 0.5 -- "
            "alpha is the median, not the mean",
            [(_density(x, alpha, s) if op == "="
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - alpha) > 1e-9
              and op != "=" else None,
              "0.5 quoted away from x = alpha -- "
              "0.5 occurs only at the median "
              "alpha; the CDF is not 0.5 "
              "elsewhere"),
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
                f"{_fmt(_density(x, alpha, s))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, alpha, s), claim, approx,
            "a log-logistic density is (beta/alpha) * "
            "(x/alpha)^(beta-1) / "
            "(1+(x/alpha)^beta)^2 for x > 0, "
            "peaking at the mode "
            "alpha*((beta-1)/(beta+1))^(1/beta) "
            "for beta > 1, then falling as a "
            "power -- why small beta has no mean",
            [(_cdf(x, alpha, s),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_density(_mode(alpha, s), alpha, s)
              if abs(x) < 1e-9 else None,
              "the peak density quoted at x = 0 -- "
              "the density at 0 is 0; it peaks at "
              "the mode")])
    # Mean exists iff beta > 1; variance/sd iff beta > 2.
    for match, kind, label, threshold, finite in (
            (mean_match, "wrong_mean", "mean", 1.0,
             lambda: _mean(alpha, s)),
            (variance_match, "wrong_variance",
             "variance", 2.0,
             lambda: _variance(alpha, s)),
            (sd_match, "wrong_standard_deviation",
             "standard deviation", 2.0,
             lambda: math.sqrt(_variance(alpha, s)))):
        if match is None:
            continue
        exists = s > threshold
        if match.group("infinite"):
            if exists:
                results.append(_issue(
                    kind, claim,
                    f"the {label} is not infinite: "
                    f"beta = {_fmt(s)} > "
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
                f"beta = {_fmt(s)} <= "
                f"{_fmt(threshold)}, so a log-logistic "
                f"distribution has no finite {label} "
                "-- the x^-beta tail is too heavy; "
                f"quote the mode {_fmt(_mode(alpha, s))} "
                f"or the median "
                f"{_fmt(_median(alpha, s))} instead")
            if abs(_num(raw) - alpha) < 1e-9:
                detail += (
                    "; alpha quoted as the " + label +
                    " -- alpha is the median, not this")
            results.append(_issue(kind, claim, detail))
            continue
        workings = {
            "wrong_mean": (
                "a log-logistic mean is "
                "alpha*(pi/beta)/sin(pi/beta) for "
                "beta > 1, above the median alpha "
                "because the heavy tail pulls it up"),
            "wrong_variance": (
                "a log-logistic variance is alpha^2 * "
                "[(2pi/beta)/sin(2pi/beta) - "
                "((pi/beta)/sin(pi/beta))^2] for beta > 2"),
            "wrong_standard_deviation": (
                "a log-logistic sd is the square root "
                "of alpha^2 * [(2pi/beta)/sin(2pi/beta) - "
                "((pi/beta)/sin(pi/beta))^2] for beta > 2"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite(), claim, approx, workings,
            [(alpha,
              f"alpha quoted as the {label} -- alpha "
              "is the median; the mean sits above it"),
             (alpha * alpha if kind == "wrong_variance"
              else None,
              "alpha^2 quoted as the variance -- "
              "squaring the median is not the "
              "log-logistic variance"),
             (_median(alpha, s)
              if kind == "wrong_mean" else None,
              "the median quoted as the mean -- "
              "the heavy tail pulls the mean "
              "above the median")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"),
            _median(alpha, s), claim, approx,
            "a log-logistic median is exactly "
            "alpha (half the mass lies above "
            "it, and none at or below 0)",
            [(s,
              "beta quoted as the median -- beta "
              "is the shape; the median is "
              "alpha, where the CDF is 0.5"),
             (_mode(alpha, s),
              "the mode quoted as the median -- "
              "mode < median here")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), _mode(alpha, s),
            claim, approx,
            "a log-logistic density peaks at "
            "alpha*((beta-1)/(beta+1))^(1/beta) "
            "for beta > 1 (at 0 for beta <= 1) -- "
            "below the median alpha, because "
            "the heavy tail drags mass right",
            [(s,
              "alpha quoted as the mode -- alpha "
              "is the median; the density peaks "
              "below it for beta > 1"),
             (_median(alpha, s),
              "the median quoted as the mode -- "
              "mode < median here"),
             (0.0,
              "0 quoted as the mode -- the "
              "support starts at 0 but the "
              "density there is 0")])
    return results


def extract_log_logistic(content: str) -> list[dict]:
    """Stated log-logistic-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_log_logistic(step.content)
        results.append({
            "step": step,
            "log_logistic_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def log_logistic(traces, *,
                     agent_name: str | None = None,
                     tag: str | None = None,
                     limit: int = 10) -> dict:
    """Audit output steps for wrong log-logistic maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in LOG_LOGISTIC_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "log_logistic_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "log_logistic_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["log_logistic_claims_checked"] \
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
                "log_logistic_claims_checked": checked,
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
        checked = agent["log_logistic_claims_checked"]
        by_agent.append({
            **agent, "log_logistic_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["log_logistic_error_rate"] is None,
        -(a["log_logistic_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_log_logistic_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_log_logistic_claims":
            steps_with_claims,
        "log_logistic_claims_checked": claims_checked,
        "log_logistic_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "log_logistic_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated log-logistic tail/point-"
            "probability, density, mean, "
            "variance, standard-deviation, "
            "median and mode claims in output "
            "steps are recomputed from alpha "
            "and beta stated with them -- so a "
            "log-logistic distribution with "
            "alpha = 2 and beta = 3 has mode "
            "1.5874, median 2, mean 2.4184, "
            "variance 3.8249, sd 1.9557, "
            "P(X <= 2) = 0.5, f(2) = 0.375, "
            "not mean/mode alpha = 2; and for "
            "beta <= 1 there is no finite mean "
            "at all, for beta <= 2 no finite "
            "variance. Conditional sentences "
            "are not parsed. The judge checks "
            "that numbers appear in evidence, "
            "never recomputes the "
            "1/(1+(x/alpha)^-beta) CDF or asks "
            "whether a moment exists, so wrong "
            "log-logistic maths passes judging "
            "whenever its numbers are grounded "
            "-- judge_passed=true on a worst "
            "step is exactly that case. "
            "Correct claims are counted, so "
            "the rate is null -- not zero -- "
            "when none was stated."),
    }
