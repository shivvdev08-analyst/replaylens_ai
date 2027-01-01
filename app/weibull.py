"""Weibull audit: characteristic life is not the mean.

A Weibull distribution models a lifetime -- time to
failure with shape k (beta) and scale lambda (eta,
the characteristic life). The scale is the age by
which 1 - exp(-1) = 63.2% have failed, whatever k
is; it is not the mean. "Weibull distribution with
shape k = 2, scale lambda = 10, so the mean is 10"
passes judging whenever 10 is grounded, even though
the mean is lambda * Gamma(1 + 1/k) = 8.862. The
variance lambda^2 * (Gamma(1 + 2/k) -
Gamma(1 + 1/k)^2) = 21.46, the median
lambda * (ln 2)^(1/k) = 8.326, the mode
lambda * ((k - 1)/k)^(1/k) = 7.071, P(X <= 5) =
1 - exp(-(5/10)^2) = 0.2212 (not the exponential
0.3935 -- shape 1), and quoting the density
f(10) = 0.0736 as P(X = 10) confuses a density
with a point probability (always 0). The hazard
h(x) = (k/lambda) (x/lambda)^(k-1) rises with age
when k > 1 (wear-out), is constant at k = 1
(exponential), and falls when k < 1 (infant
mortality) -- quoting 1/lambda as the hazard at
every age assumes the exponential case.

This audit extracts stated tail/point-probability,
density, hazard, mean, variance, standard-
deviation, median and mode claims and recomputes
them from shape and scale stated in the same
sentence.

Kinds: wrong_probability, wrong_density,
wrong_hazard, wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median, wrong_mode,
invalid_configuration (shape/scale <= 0,
probability outside [0, 1], negative mean/median/
mode/variance/sd/density/hazard).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "weibull distribution"/"weibull-distributed"
and state shape plus scale with the claim -- a
bare Weibull(a, b) pair is not parsed, because
texts disagree on which argument is the shape;
inverse Weibull sentences (the separate
inverse-Weibull audit) and conditional
sentences are not parsed. "About"
widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

WEIBULL_KINDS = (
    "wrong_probability", "wrong_density",
    "wrong_hazard", "wrong_mean", "wrong_variance",
    "wrong_standard_deviation", "wrong_median",
    "wrong_mode", "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"memoryless|given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"(?<!inverse )(?<!inverse-)"
    r"weibull\s*(?:distribution|distributed)",
    re.IGNORECASE)
_SHAPE_RES = (
    re.compile(
        rf"shape\s*(?:k|beta|β)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bk\b|beta|β)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_SCALE_RES = (
    re.compile(
        rf"(?:scale|characteristic\s+life)\s*"
        rf"(?:lambda|λ|eta|η)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:lambda|λ|eta|η)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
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
_HAZARD_RES = (
    re.compile(
        rf"\bh\(\s*(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)\s*"
        rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"hazard\s*(?:rate\s*)?(?:at\s+)?"
        rf"(?:x\s*=\s*)?(?P<x>{_NUM})"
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


def _cdf(x, k, lam):
    if x <= 0.0:
        return 0.0
    return 1.0 - math.exp(-((x / lam) ** k))


def _density(x, k, lam):
    if x < 0.0:
        return 0.0
    if x == 0.0:
        if k < 1.0:
            return math.inf
        return 1.0 / lam if k == 1.0 else 0.0
    return ((k / lam) * (x / lam) ** (k - 1.0)
            * math.exp(-((x / lam) ** k)))


def _hazard(x, k, lam):
    if x < 0.0:
        return 0.0
    if x == 0.0:
        if k < 1.0:
            return math.inf
        return 1.0 / lam if k == 1.0 else 0.0
    return (k / lam) * (x / lam) ** (k - 1.0)


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    shape_match = _first(_SHAPE_RES, sentence)
    scale_match = _first(_SCALE_RES, sentence)
    if shape_match is None or scale_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    density_matches = [
        m for pat in _DENSITY_RES
        for m in pat.finditer(sentence)]
    hazard_matches = [
        m for pat in _HAZARD_RES
        for m in pat.finditer(sentence)]
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and not density_matches
            and not hazard_matches
            and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    k = _num(shape_match.group("value"))
    lam = _num(scale_match.group("value"))
    if k <= 0 or lam <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"shape k = {_fmt(k)}, scale lambda = "
            f"{_fmt(lam)} is impossible: a Weibull "
            "distribution needs shape and scale both "
            "positive")]
    g1 = math.gamma(1.0 + 1.0 / k)
    mean = lam * g1
    variance = lam ** 2 * (math.gamma(1.0 + 2.0 / k)
                           - g1 ** 2)
    sd = math.sqrt(variance)
    median = lam * math.log(2.0) ** (1.0 / k)
    mode = (lam * ((k - 1.0) / k) ** (1.0 / k)
            if k > 1.0 else 0.0)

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
            expected = _cdf(x, k, lam)
        else:
            expected = 1.0 - _cdf(x, k, lam)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        density = _density(x, k, lam)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"Weibull distribution with shape k = "
            f"{_fmt(k)}, scale lambda = {_fmt(lam)}: "
            "P(X <= x) = 1 - exp(-(x / lambda)^k)",
            [(density if op == "=" and math.isfinite(density)
              else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (1.0 - math.exp(-x / lam)
              if op in ("<=", "≤", "<") and x >= 0
              and k != 1.0 else None,
              "the exponential answer 1 - exp(-x / "
              "lambda) -- that is shape k = 1 "
              "(constant hazard); shape k raises "
              "x / lambda to the power k first"),
             (math.exp(-x / lam)
              if op in (">", ">=", "≥") and x >= 0
              and k != 1.0 else None,
              "the exponential survival exp(-x / "
              "lambda) -- that is shape k = 1; "
              "survival here is exp(-(x / lambda)^k)"),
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
                f"{_fmt(_density(x, k, lam))})"))
            continue
        expected = _density(x, k, lam)
        if not math.isfinite(expected):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is unbounded, not "
                f"{_fmt(_num(raw))}: with shape k below "
                "1 the Weibull density blows up at 0"))
            continue
        _check(
            results, "wrong_density", label, raw,
            expected, claim, approx,
            "a Weibull density is (k / lambda) "
            "(x / lambda)^(k - 1) exp(-(x / lambda)^k) "
            "for x >= 0, 0 below",
            [(_cdf(x, k, lam),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_hazard(x, k, lam)
              if _hazard(x, k, lam) != expected else None,
              "the hazard h(x) quoted as the density "
              "-- the density is the hazard times "
              "survival, f(x) = h(x) exp(-(x/lambda)^k)")])
    for m in hazard_matches:
        x, raw = _num(m.group("x")), m.group("value")
        label = f"the hazard h({_fmt(x)})"
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a hazard of {_fmt(_num(raw))} is "
                "impossible: hazards are never negative "
                f"(here {label} = "
                f"{_fmt(_hazard(x, k, lam))})"))
            continue
        expected = _hazard(x, k, lam)
        if not math.isfinite(expected):
            results.append(_issue(
                "wrong_hazard", claim,
                f"{label} is unbounded, not "
                f"{_fmt(_num(raw))}: with shape k below "
                "1 the Weibull hazard blows up at 0"))
            continue
        _check(
            results, "wrong_hazard", label, raw,
            expected, claim, approx,
            "a Weibull hazard is (k / lambda) "
            "(x / lambda)^(k - 1) -- rising with age "
            "when k > 1, constant only at k = 1",
            [(1.0 / lam if k != 1.0 else None,
              "1 / lambda quoted as the hazard -- "
              "that constant hazard is the exponential "
              "case k = 1; with k away from 1 the "
              "hazard changes with age"),
             (_density(x, k, lam)
              if _density(x, k, lam) != expected else None,
              "the density f(x) quoted as the hazard "
              "-- the hazard divides the density by "
              "survival, h(x) = f(x) / P(X > x)")])
    if mean_match is not None:
        raw = mean_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(_num(raw))} is "
                "impossible: a Weibull variable is a "
                "positive lifetime, so its mean "
                f"lambda * Gamma(1 + 1/k) = "
                f"{_fmt(mean)} is positive"))
        else:
            _check(
                results, "wrong_mean", "the mean", raw,
                mean, claim, approx,
                "a Weibull mean is lambda * "
                f"Gamma(1 + 1/k) = {_fmt(lam)} * "
                f"{_fmt(g1)}",
                [(lam if lam != mean else None,
                  "the scale lambda (characteristic "
                  "life) quoted as the mean -- lambda "
                  "is the age by which 63.2% have "
                  "failed, 1 - exp(-1), whatever k is; "
                  "the mean multiplies it by "
                  "Gamma(1 + 1/k)"),
                 (median if median != mean else None,
                  "the median quoted as the mean -- "
                  "the median is lambda * (ln 2)^(1/k), "
                  "the mean lambda * Gamma(1 + 1/k)"),
                 (mode if mode != mean else None,
                  "the mode quoted as the mean -- the "
                  "peak sits below the mean here")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                "negative (here variance = "
                f"{_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "a Weibull variance is lambda^2 * "
                "(Gamma(1 + 2/k) - Gamma(1 + 1/k)^2)",
                [(lam ** 2 if lam ** 2 != variance
                  else None,
                  "lambda^2 quoted as the variance -- "
                  "that is the exponential variance "
                  "(shape k = 1); the bracket "
                  "Gamma(1 + 2/k) - Gamma(1 + 1/k)^2 "
                  "shrinks or stretches it"),
                 (mean ** 2 if mean ** 2 != variance
                  else None,
                  "the mean squared quoted as the "
                  "variance -- variance is "
                  "E[X^2] - mean^2, not mean^2")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd,
                claim, approx,
                "the sd of a Weibull is lambda * "
                "sqrt(Gamma(1 + 2/k) - Gamma(1 + 1/k)^2)",
                [(variance if variance != sd else None,
                  "the variance quoted as the standard "
                  "deviation -- the sd is its square root"),
                 (lam if lam != sd else None,
                  "the scale lambda quoted as the sd -- "
                  "that is the exponential sd (shape "
                  "k = 1, where sd equals the mean)")])
    if median_match is not None:
        raw = median_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                "impossible: a Weibull variable is "
                f"positive (here the median is "
                f"{_fmt(median)})"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a Weibull median is lambda * "
                "(ln 2)^(1/k), the x with "
                "exp(-(x / lambda)^k) = 0.5",
                [(mean if mean != median else None,
                  "the mean quoted as the median -- "
                  "half fail by lambda * (ln 2)^(1/k), "
                  "not by the mean"),
                 (lam if lam != median else None,
                  "the scale lambda quoted as the "
                  "median -- 63.2% fail by lambda, "
                  "not 50%")])
    if mode_match is not None:
        raw = mode_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(_num(raw))} is "
                "impossible: a Weibull variable is "
                "positive"))
        else:
            _check(
                results, "wrong_mode", "the mode", raw,
                mode, claim, approx,
                "a Weibull density peaks at lambda * "
                "((k - 1) / k)^(1/k) for shape k > 1, "
                "and at 0 at or below that",
                [(mean if mean != mode else None,
                  "the mean quoted as the mode -- the "
                  "peak is lambda * ((k - 1)/k)^(1/k)"),
                 (lam if lam != mode else None,
                  "the scale lambda quoted as the mode "
                  "-- lambda is the 63.2%-failed age, "
                  "not the density peak")])
    return results


def extract_weibull(content: str) -> list[dict]:
    """Stated Weibull-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_weibull(step.content)
        results.append({
            "step": step,
            "weibull_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def weibull(traces, *,
            agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong Weibull maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in WEIBULL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "weibull_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["weibull_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["weibull_claims_checked"] += checked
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
                "weibull_claims_checked": checked,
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
        checked = agent["weibull_claims_checked"]
        by_agent.append({
            **agent, "weibull_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["weibull_error_rate"] is None,
        -(a["weibull_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_weibull_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_weibull_claims": steps_with_claims,
        "weibull_claims_checked": claims_checked,
        "weibull_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "weibull_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Weibull tail/point-probability, "
            "density, hazard, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from shape and scale stated with them -- "
            "so a Weibull distribution with shape "
            "k = 2, scale lambda = 10 gives mean "
            "lambda * Gamma(1 + 1/k) = 8.862, not 10 "
            "(lambda is the characteristic life, the "
            "age by which 63.2% have failed), "
            "variance 21.46, median 8.326, mode "
            "7.071, P(X <= 5) = 0.2212 and hazard "
            "h(10) = 0.2. A bare Weibull(a, b) pair "
            "is not parsed, because texts disagree "
            "on which argument is the shape; "
            "conditional sentences are not parsed. "
            "The judge checks that numbers appear in "
            "evidence, never recomputes "
            "Gamma(1 + 1/k) or 1 - exp(-(x/lambda)^k), "
            "so wrong Weibull maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
