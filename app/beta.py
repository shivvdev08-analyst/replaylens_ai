"""Beta audit: a proportion on [0, 1].

Beta(alpha, beta) models a proportion/rate, so its
mean is alpha / (alpha + beta) -- the share of the
total shape -- not alpha / beta: "beta distribution
with alpha = 2, beta = 5, so the mean is 0.4" passes
judging whenever 0.4 is grounded, even though
0.4 = alpha / beta is the odds-like ratio and the
mean is 2/7 = 0.286. The variance
alpha beta / ((alpha + beta)^2 (alpha + beta + 1))
= 0.0255 has a +1 that is easy to drop (0.0292
without it), the mode (alpha - 1) / (alpha + beta - 2)
= 0.2 is not the mean, and quoting the density
f(0.2) = 2.4576 as P(X = 0.2) confuses a density
(which may exceed 1) with a point probability
(always 0 for a continuous variable).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from alpha and
beta stated in the same sentence. The CDF is the
regularized incomplete beta I_x(alpha, beta),
evaluated with a continued fraction; the median is
found by bisection on that CDF (no closed form).

Kinds: wrong_probability, wrong_density, wrong_mean,
wrong_variance, wrong_standard_deviation,
wrong_median, wrong_mode, invalid_configuration
(alpha or beta <= 0, probability outside [0, 1],
mean/median/mode outside [0, 1], negative
variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "beta distribution"/"beta-distributed" or
Beta(alpha, beta) and state alpha and beta with the
claim; conditional sentences are not parsed. "About"
widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

BETA_KINDS = (
    "wrong_probability", "wrong_density", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_median", "wrong_mode",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"memoryless|given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"beta\s*(?:distribution|distributed|\()", re.IGNORECASE)
_PAIR_RE = re.compile(
    rf"beta\s*\(\s*(?P<alpha>{_NUM})\s*,\s*"
    rf"(?P<beta>{_NUM})\s*\)", re.IGNORECASE)
_ALPHA_RES = (
    re.compile(
        rf"(?:alpha|α)\s*(?:is|=|:)?\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_BETA_RES = (
    re.compile(
        rf"(?:beta|β)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"(?:beta|β)\s+(?P<value>{_NUM})\b",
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


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = (-(a + m) * (qab + m) * x
              / ((a + m2) * (qap + m2)))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _cdf(x, a, b):
    """P(X <= x) = I_x(a, b), regularized incomplete beta."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a)
              - math.lgamma(b) + a * math.log(x)
              + b * math.log(1.0 - x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _density(x, a, b):
    if x < 0.0 or x > 1.0:
        return 0.0
    if x == 0.0:
        if a < 1.0:
            return math.inf
        return b if a == 1.0 else 0.0
    if x == 1.0:
        if b < 1.0:
            return math.inf
        return a if b == 1.0 else 0.0
    return math.exp(
        (a - 1.0) * math.log(x)
        + (b - 1.0) * math.log(1.0 - x)
        - (math.lgamma(a) + math.lgamma(b)
           - math.lgamma(a + b)))


def _median(a, b):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _cdf(mid, a, b) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _modes(a, b):
    """Maximiser(s) of the density; None = flat (uniform)."""
    if a > 1.0 and b > 1.0:
        return [(a - 1.0) / (a + b - 2.0)]
    if a == 1.0 and b == 1.0:
        return None
    if a < 1.0 and b < 1.0:
        return [0.0, 1.0]
    if a <= 1.0:
        return [0.0]
    return [1.0]


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    pair = _PAIR_RE.search(sentence)
    if pair is not None:
        alpha_raw, beta_raw = (pair.group("alpha"),
                               pair.group("beta"))
    else:
        alpha_match = next(
            (m for pat in _ALPHA_RES
             if (m := pat.search(sentence))), None)
        beta_match = next(
            (m for pat in _BETA_RES
             if (m := pat.search(sentence))), None)
        if alpha_match is None or beta_match is None:
            return []
        alpha_raw = alpha_match.group("value")
        beta_raw = beta_match.group("value")
    px_matches = list(_PX_RE.finditer(sentence))
    density_matches = [
        m for pat in _DENSITY_RES
        for m in pat.finditer(sentence)]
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
    a, b = _num(alpha_raw), _num(beta_raw)
    if a <= 0 or b <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"alpha = {_fmt(a)}, beta = {_fmt(b)} is "
            "impossible: a beta distribution needs both "
            "shape parameters positive")]
    total = a + b
    mean = a / total
    variance = a * b / (total ** 2 * (total + 1.0))
    sd = math.sqrt(variance)
    median = _median(a, b)
    modes = _modes(a, b)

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
        density = _density(x, a, b)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"beta distribution with alpha = {_fmt(a)}, "
            f"beta = {_fmt(b)} on [0, 1]: "
            "P(X <= x) = I_x(alpha, beta), the "
            "regularized incomplete beta",
            [(density if op == "=" and math.isfinite(density)
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density may exceed 1 and is not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (x if op in ("<=", "≤", "<")
              and 0.0 <= x <= 1.0 else None,
              "the uniform answer P(X <= x) = x -- that "
              "is Beta(1, 1); alpha and beta tilt the "
              "mass, so the CDF is I_x(alpha, beta)"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the two tails sum to 1")],
            percent="%" in raw)
    for m in density_matches:
        x, raw = _num(m.group("x")), m.group("value")
        label = f"the density f({_fmt(x)})"
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a density of {_fmt(_num(raw))} is "
                "impossible: densities are never negative "
                f"(here {label} = "
                f"{_fmt(_density(x, a, b))})"))
            continue
        expected = _density(x, a, b)
        if not math.isfinite(expected):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is unbounded, not "
                f"{_fmt(_num(raw))}: with a shape "
                "parameter below 1 the beta density "
                "blows up at that endpoint"))
            continue
        _check(
            results, "wrong_density", label, raw,
            expected, claim, approx,
            "a beta density is x^(alpha - 1) "
            "(1 - x)^(beta - 1) / B(alpha, beta) on "
            "[0, 1], 0 outside",
            [(_cdf(x, a, b),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x")])
    if mean_match is not None:
        raw = mean_match.group("value")
        if not 0.0 <= _num(raw) <= 1.0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(_num(raw))} is "
                "impossible: a beta variable lives on "
                "[0, 1], so its mean alpha / (alpha + "
                f"beta) = {_fmt(mean)} lies there too"))
        else:
            _check(
                results, "wrong_mean", "the mean", raw,
                mean, claim, approx,
                f"a beta mean is alpha / (alpha + beta) "
                f"= {_fmt(a)} / {_fmt(total)} -- the "
                "share of the total shape",
                [(a / b,
                  "alpha / beta quoted as the mean -- "
                  "that is an odds-like ratio; the mean "
                  "divides by alpha + beta, not beta "
                  "alone"),
                 (b / total,
                  "beta / (alpha + beta) quoted as the "
                  "mean -- alpha and beta are swapped; "
                  "the mean leans toward the larger "
                  "shape parameter's side")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                "negative (here variance = alpha beta / "
                "((alpha + beta)^2 (alpha + beta + 1)) "
                f"= {_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "a beta variance is alpha beta / "
                "((alpha + beta)^2 (alpha + beta + 1))",
                [(a * b / total ** 3,
                  "the +1 dropped: alpha beta / "
                  "(alpha + beta)^3 -- the denominator "
                  "is (alpha + beta)^2 (alpha + beta "
                  "+ 1)")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                "is sqrt(alpha beta / ((alpha + beta)^2 "
                f"(alpha + beta + 1))) = {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd,
                claim, approx,
                "the sd of a beta is sqrt(alpha beta / "
                "((alpha + beta)^2 (alpha + beta + 1)))",
                [(variance if variance != sd else None,
                  "the variance quoted as the standard "
                  "deviation -- the sd is its square root")])
    if median_match is not None:
        raw = median_match.group("value")
        if not 0.0 <= _num(raw) <= 1.0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                "impossible: a beta variable lives on "
                f"[0, 1] (here the median is "
                f"{_fmt(median)})"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a beta median has no closed form; it "
                "is the x with I_x(alpha, beta) = 0.5, "
                "found numerically",
                [(mean if mean != median else None,
                  "the mean quoted as the median -- a "
                  "skewed beta pulls the mean toward "
                  "the long tail, away from the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if not 0.0 <= claimed <= 1.0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: a beta variable lives on "
                "[0, 1]"))
        elif modes is None or claimed in modes:
            results.append({"kind": None, "claim": claim})
        else:
            _check(
                results, "wrong_mode", "the mode", raw,
                modes[0], claim, approx,
                "a beta density peaks at "
                + " and ".join(_fmt(m) for m in modes)
                + (" ((alpha - 1) / (alpha + beta - 2) "
                   "when both shapes exceed 1)"
                   if a > 1.0 and b > 1.0 else
                   " (a shape at or below 1 pushes the "
                   "peak to an endpoint)"),
                [(mean if mean not in modes else None,
                  "the mean quoted as the mode -- the "
                  "mode is (alpha - 1) / (alpha + beta "
                  "- 2), the mean alpha / (alpha + "
                  "beta); the -1/-2 shift matters")])
    return results


def extract_beta(content: str) -> list[dict]:
    """Stated beta-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_beta(step.content)
        results.append({
            "step": step,
            "beta_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def beta(traces, *,
         agent_name: str | None = None,
         tag: str | None = None,
         limit: int = 10) -> dict:
    """Audit output steps for wrong beta maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in BETA_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "beta_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["beta_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["beta_claims_checked"] += checked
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
                "beta_claims_checked": checked,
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
        checked = agent["beta_claims_checked"]
        by_agent.append({
            **agent, "beta_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["beta_error_rate"] is None,
        -(a["beta_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_beta_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_beta_claims": steps_with_claims,
        "beta_claims_checked": claims_checked,
        "beta_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "beta_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated beta tail/point-probability, "
            "density, mean, variance, standard-"
            "deviation, median and mode claims in "
            "output steps are recomputed from alpha "
            "and beta stated with them -- so a beta "
            "distribution with alpha = 2, beta = 5 "
            "gives mean alpha / (alpha + beta) = "
            "0.286, not 0.4 (0.4 = alpha / beta is "
            "an odds-like ratio), variance alpha "
            "beta / ((alpha + beta)^2 (alpha + beta "
            "+ 1)) = 0.0255, mode (alpha - 1) / "
            "(alpha + beta - 2) = 0.2, and "
            "P(X <= 0.5) = I_0.5(2, 5) = 0.8906. "
            "Conditional sentences are not parsed. "
            "The judge checks that numbers appear in "
            "evidence, never recomputes alpha / "
            "(alpha + beta) or I_x(alpha, beta), so "
            "wrong beta maths passes judging whenever "
            "its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
