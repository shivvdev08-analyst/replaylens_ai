"""Inverse Weibull audit: not the plain Weibull.

Parameterization used here, stated explicitly
because sources differ: shape c > 0, scale
lambda > 0, support x > 0, density
f(x) = (c/lambda)*(lambda/x)^(c+1)*
exp(-(lambda/x)^c), CDF
F(x) = 1 - exp(-(lambda/x)^c), survival
exp(-(lambda/x)^c). It is the distribution of
1/Y for a Weibull Y, so every plain-Weibull
formula flips: mean lambda*Gamma(1-1/c) only
if c > 1 (not lambda*Gamma(1+1/c)), variance
lambda^2*[Gamma(1-2/c)-Gamma(1-1/c)^2] only
if c > 2, skewness from raw moments
lambda^k*Gamma(1-k/c) only if c > 3 -- a
finite mean at c <= 1, variance/sd at c <= 2
or skewness at c <= 3 is impossible, the
right tail is too heavy. Median
lambda/(ln2)^(1/c) (not lambda*(ln2)^(1/c)),
mode lambda*(c/(c+1))^(1/c) (not
lambda*((c-1)/c)^(1/c)). Shape c = 2, scale
lambda = 1: mean Gamma(0.5) = sqrt(pi) =
1.7725 (not the Weibull mean Gamma(1.5) =
0.8862), median 1/sqrt(ln2) = 1.2011 (not
0.8326), mode sqrt(2/3) = 0.8165 (not
sqrt(1/2) = 0.7071), P(X <= 2) =
1 - exp(-0.25) = 0.2212 (not the Weibull CDF
1 - exp(-4) = 0.9817), P(X > 2) = 0.7788,
density at 2 is 0.1947, and the variance
does not exist at c = 2. Shape c = 4, scale
lambda = 1: mean 1.2254, variance 0.2708,
sd 0.5204, median 1.0960, mode 0.9457,
skewness 5.6051. Sentence must say inverse
Weibull distribution/distributed/variable
and state both shape c and scale lambda
(the words shape/scale required -- bare
c = .. / lambda = .. are ambiguous); bare
InverseWeibull(2, 1), plain Weibull and
conditional not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

INVERSE_WEIBULL_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_median", "wrong_mode",
    "wrong_skewness", "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\binverse[-\s]+weibull[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_C_RES = (
    re.compile(
        rf"\bshape\s+(?:parameter\s+)?c\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bshape\s+parameter\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_LAMBDA_RES = (
    re.compile(
        rf"\bscale\s+(?:parameter\s+)?"
        rf"(?:lambda|λ)\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bscale\s+parameter\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)

_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*\+?"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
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
_SKEWNESS_RE = re.compile(
    r"\bskewness\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _param(sentence, patterns):
    for pattern in patterns:
        match = pattern.search(sentence)
        if match is not None:
            return match
    return None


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
    if not approx and kind == "wrong_probability":
        tolerance = min(tolerance, 0.05)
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


def _survival(x, c, lam):
    if x <= 0:
        return 1.0
    log_t = c * math.log(lam / x)
    if log_t > 50.0:
        return 0.0
    return math.exp(-math.exp(log_t))


def _cdf(x, c, lam):
    if x <= 0:
        return 0.0
    return 1.0 - _survival(x, c, lam)


def _density(x, c, lam):
    if x <= 0:
        return 0.0
    log_t = c * math.log(lam / x)
    if log_t > 50.0:
        return 0.0
    log_f = (math.log(c / lam)
             + (c + 1.0) * math.log(lam / x)
             - math.exp(log_t))
    if log_f < -745.0:
        return 0.0
    return math.exp(log_f)


def _prob(op, x, c, lam):
    if op == "=":
        return 0.0
    cdf = _cdf(x, c, lam)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _weibull_skewness(c, lam):
    r1, r2, r3 = (lam ** k * math.gamma(1.0 + k / c)
                  for k in (1, 2, 3))
    return ((r3 - 3.0 * r1 * r2 + 2.0 * r1 ** 3)
            / (r2 - r1 * r1) ** 1.5)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    c_match = _param(sentence, _C_RES)
    lam_match = _param(sentence, _LAMBDA_RES)
    if c_match is None or lam_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    skewness_match = _SKEWNESS_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None
            and skewness_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    c = _num(c_match.group("value"))
    lam = _num(lam_match.group("value"))
    if c <= 0 or lam <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"shape c = {_fmt(c)}, scale lambda = "
            f"{_fmt(lam)} is impossible: an inverse "
            "Weibull shape c and scale lambda must "
            "both be positive")]
    mean = (lam * math.gamma(1.0 - 1.0 / c)
            if c > 1 else None)
    variance = (lam * lam * (math.gamma(1.0 - 2.0 / c)
                             - math.gamma(1.0 - 1.0 / c) ** 2)
                if c > 2 else None)
    sd = math.sqrt(variance) if variance is not None else None
    median = lam / math.log(2.0) ** (1.0 / c)
    mode = lam * (c / (c + 1.0)) ** (1.0 / c)
    skewness = None
    if c > 3:
        r1, r2, r3 = (lam ** k * math.gamma(1.0 - k / c)
                      for k in (1, 2, 3))
        skewness = ((r3 - 3.0 * r1 * r2 + 2.0 * r1 ** 3)
                    / (r2 - r1 * r1) ** 1.5)
    # Plain-Weibull values with the same c, lambda:
    # the traps every formula flips into.
    w_mean = lam * math.gamma(1.0 + 1.0 / c)
    w_variance = lam * lam * (
        math.gamma(1.0 + 2.0 / c)
        - math.gamma(1.0 + 1.0 / c) ** 2)
    w_sd = math.sqrt(w_variance)
    w_median = lam * math.log(2.0) ** (1.0 / c)
    w_mode = (lam * ((c - 1.0) / c) ** (1.0 / c)
              if c > 1 else 0.0)
    params = f"shape c = {_fmt(c)}, scale lambda = {_fmt(lam)}"

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, c, lam)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        weibull_cdf = (1.0 - math.exp(-((x / lam) ** c))
                       if x > 0 else None)
        weibull_survival = (math.exp(-((x / lam) ** c))
                            if x > 0 else None)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "an inverse Weibull CDF is "
            "1 - exp(-(lambda/x)^c) "
            f"for x > 0, here {params}",
            [(_density(x, c, lam)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- an inverse Weibull "
              "variable is continuous, so "
              "P(X = x) = 0 at every point"),
             (weibull_cdf
              if op in ("<=", "≤", "<") else None,
              "the plain Weibull CDF "
              "1 - exp(-(x/lambda)^c) quoted -- "
              "the inverse Weibull CDF is "
              "1 - exp(-(lambda/x)^c), with "
              "lambda/x where the Weibull has "
              "x/lambda"),
             (weibull_survival
              if op in (">=", "≥", ">") else None,
              "the plain Weibull survival "
              "exp(-(x/lambda)^c) quoted -- "
              "the inverse Weibull survival is "
              "exp(-(lambda/x)^c)"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        if mean is None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite mean of {_fmt(_num(raw))} "
                "is impossible: an inverse Weibull "
                "mean lambda*Gamma(1-1/c) exists "
                f"only for c > 1, here {params} -- "
                "the right tail is too heavy, so "
                "the mean does not exist (the mode "
                "and median still do)"))
        else:
            _check(
                results, "wrong_mean", "the mean",
                raw, mean, claim, approx,
                "an inverse Weibull mean is "
                "lambda*Gamma(1-1/c) (c > 1), "
                f"here {params}",
                [(w_mean,
                  "the plain Weibull mean "
                  "lambda*Gamma(1+1/c) quoted as "
                  "the mean -- the inverse "
                  "Weibull mean is "
                  "lambda*Gamma(1-1/c), with "
                  "1-1/c where the Weibull has "
                  "1+1/c"),
                 (lam if lam != mean else None,
                  "the scale lambda quoted as the "
                  "mean -- the mean is "
                  "lambda*Gamma(1-1/c)"),
                 (mode if mode != mean else None,
                  "the mode quoted as the mean"),
                 (median if median != mean else None,
                  "the median quoted as the mean")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variance is never "
                "negative"))
        elif variance is None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite variance of "
                f"{_fmt(_num(raw))} is impossible: "
                "an inverse Weibull variance "
                "lambda^2*[Gamma(1-2/c)-"
                "Gamma(1-1/c)^2] exists only for "
                f"c > 2, here {params} -- the "
                "right tail is too heavy, so the "
                "variance does not exist"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "an inverse Weibull variance is "
                "lambda^2*[Gamma(1-2/c)-"
                "Gamma(1-1/c)^2] (c > 2), "
                f"here {params}",
                [(w_variance,
                  "the plain Weibull variance "
                  "lambda^2*[Gamma(1+2/c)-"
                  "Gamma(1+1/c)^2] quoted as the "
                  "variance -- the inverse "
                  "Weibull variance uses 1-2/c "
                  "and 1-1/c"),
                 (sd,
                  "the standard deviation quoted "
                  "as the variance -- square it")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "it is never negative"))
        elif sd is None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "an inverse Weibull sd exists "
                "only for c > 2 (it is the square "
                "root of lambda^2*[Gamma(1-2/c)-"
                f"Gamma(1-1/c)^2]), here {params} "
                "-- the right tail is too heavy, "
                "so the sd does not exist"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation",
                raw, sd, claim, approx,
                "an inverse Weibull sd is the "
                "square root of lambda^2*"
                "[Gamma(1-2/c)-Gamma(1-1/c)^2] "
                f"(c > 2), here {params}",
                [(w_sd,
                  "the plain Weibull sd quoted "
                  "as the sd -- the inverse "
                  "Weibull sd uses 1-2/c and "
                  "1-1/c in the Gamma terms"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, median, claim, approx,
            "an inverse Weibull median is "
            "lambda/(ln2)^(1/c), "
            f"here {params}",
            [(w_median,
              "the plain Weibull median "
              "lambda*(ln2)^(1/c) quoted as "
              "the median -- the inverse "
              "Weibull median divides by "
              "(ln2)^(1/c) instead of "
              "multiplying"),
             (mean if mean is not None
              and mean != median else None,
              "the mean quoted as the median"),
             (mode if mode != median else None,
              "the mode quoted as the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mode, claim, approx,
            "an inverse Weibull mode is "
            "lambda*(c/(c+1))^(1/c), "
            f"here {params}",
            [(w_mode,
              "the plain Weibull mode "
              "lambda*((c-1)/c)^(1/c) quoted "
              "as the mode -- the inverse "
              "Weibull mode is "
              "lambda*(c/(c+1))^(1/c)"),
             (mean if mean is not None
              and mean != mode else None,
              "the mean quoted as the mode"),
             (median if median != mode else None,
              "the median quoted as the mode")])
    if skewness_match is not None:
        raw = skewness_match.group("value")
        if skewness is None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite skewness of "
                f"{_fmt(_num(raw))} is impossible: "
                "an inverse Weibull skewness "
                "from raw moments "
                "lambda^k*Gamma(1-k/c) exists "
                f"only for c > 3, here {params} "
                "-- the right tail is too heavy, "
                "so the skewness does not exist"))
        else:
            _check(
                results, "wrong_skewness", "the skewness",
                raw, skewness, claim, approx,
                "an inverse Weibull skewness "
                "comes from raw moments "
                "lambda^k*Gamma(1-k/c) (c > 3), "
                f"here {params}",
                [(_weibull_skewness(c, lam),
                  "the plain Weibull skewness "
                  "quoted -- the inverse Weibull "
                  "raw moments are "
                  "lambda^k*Gamma(1-k/c), not "
                  "lambda^k*Gamma(1+k/c)"),
                 (0.0,
                  "zero skewness quoted -- an "
                  "inverse Weibull variable is "
                  "right-skewed, never symmetric")])
    return results


def extract_inverse_weibull(content: str) -> list[dict]:
    """Stated inverse Weibull claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_inverse_weibull(step.content)
        results.append({
            "step": step,
            "inverse_weibull_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def inverse_weibull(traces, *,
                    agent_name: str | None = None,
                    tag: str | None = None,
                    limit: int = 10) -> dict:
    """Audit output steps for wrong inverse Weibull maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in INVERSE_WEIBULL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "inverse_weibull_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["inverse_weibull_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["inverse_weibull_claims_checked"] += checked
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
                "inverse_weibull_claims_checked": checked,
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
        checked = agent["inverse_weibull_claims_checked"]
        by_agent.append({
            **agent, "inverse_weibull_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["inverse_weibull_error_rate"] is None,
        -(a["inverse_weibull_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_inverse_weibull_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_inverse_weibull_claims": steps_with_claims,
        "inverse_weibull_claims_checked": claims_checked,
        "inverse_weibull_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "inverse_weibull_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated inverse Weibull probability, "
            "mean, variance, standard-deviation, "
            "median, mode and skewness claims in "
            "output steps are recomputed from "
            "shape c and scale lambda stated "
            "with them (parameterization: density "
            "(c/lambda)*(lambda/x)^(c+1)*"
            "exp(-(lambda/x)^c), CDF "
            "1 - exp(-(lambda/x)^c), x > 0) -- "
            "shape c = 2, scale lambda = 1 has "
            "mean 1.7725, median 1.2011, mode "
            "0.8165, P(X <= 2) = 0.2212 and "
            "P(X > 2) = 0.7788, not the plain "
            "Weibull mean 0.8862, median 0.8326, "
            "mode 0.7071 or CDF 0.9817, and no "
            "finite variance at c = 2, mean at "
            "c <= 1 or skewness at c <= 3, "
            "however grounded. Conditional "
            "sentences are not parsed. The "
            "judge checks that numbers appear "
            "in evidence, never recomputes the "
            "inverse Weibull CDF "
            "1 - exp(-(lambda/x)^c), so wrong "
            "inverse Weibull maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on a "
            "worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when "
            "none was stated."),
    }
