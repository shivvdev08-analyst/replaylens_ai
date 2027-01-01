"""Lomax audit: Pareto type II, shifted to zero.

Parameterization used here, stated explicitly
because sources differ: shape alpha > 0, scale
lambda > 0, support x >= 0, density
f(x) = (alpha/lambda)*(1+x/lambda)^-(alpha+1),
CDF F(x) = 1 - (lambda/(lambda+x))^alpha,
survival (lambda/(lambda+x))^alpha. It is a
plain Pareto (type I, minimum xm = lambda)
shifted left by lambda, so the plain-Pareto
mean/median/mode are all too big by lambda:
mean lambda/(alpha-1) only if alpha > 1 (not
alpha*lambda/(alpha-1)), variance
alpha*lambda^2/((alpha-1)^2*(alpha-2)) only
if alpha > 2, skewness
2*(1+alpha)/(alpha-3)*sqrt((alpha-2)/alpha)
only if alpha > 3 -- a finite mean at
alpha <= 1, variance/sd at alpha <= 2 or
skewness at alpha <= 3 is impossible, the
right tail is too heavy. Median
lambda*(2^(1/alpha)-1) (not
lambda*2^(1/alpha)), mode 0 (not lambda).
Shape alpha = 4, scale lambda = 2: mean
2/3 = 0.6667 (not the plain Pareto mean
2.6667), variance 0.8889, sd 0.9428, median
0.3784 (not 2.3784), mode 0 (not 2),
skewness 7.0711, P(X <= 2) = 0.9375,
P(X > 2) = 0.0625, density at 2 is 0.0625.
Shape alpha = 2, scale lambda = 1: mean 1,
median 0.4142, mode 0, P(X <= 1) = 0.75,
variance does not exist. Sentence must say
Lomax distribution/distributed/variable and
state both shape alpha and scale lambda
(the words shape/scale required -- bare
alpha = .. / lambda = .. are ambiguous);
bare Lomax(4, 2), plain Pareto and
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

LOMAX_KINDS = (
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
    r"\blomax[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_ALPHA_RES = (
    re.compile(
        rf"\bshape\s+(?:parameter\s+)?(?:alpha|α)\s*"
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


def _survival(x, alpha, lam):
    if x <= 0:
        return 1.0
    return (lam / (lam + x)) ** alpha


def _cdf(x, alpha, lam):
    if x <= 0:
        return 0.0
    return 1.0 - _survival(x, alpha, lam)


def _density(x, alpha, lam):
    if x < 0:
        return 0.0
    return (alpha / lam) * (1.0 + x / lam) ** (-(alpha + 1.0))


def _prob(op, x, alpha, lam):
    if op == "=":
        return 0.0
    cdf = _cdf(x, alpha, lam)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    alpha_match = _param(sentence, _ALPHA_RES)
    lam_match = _param(sentence, _LAMBDA_RES)
    if alpha_match is None or lam_match is None:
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
    alpha = _num(alpha_match.group("value"))
    lam = _num(lam_match.group("value"))
    if alpha <= 0 or lam <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"shape alpha = {_fmt(alpha)}, scale lambda = "
            f"{_fmt(lam)} is impossible: a Lomax "
            "shape alpha and scale lambda must "
            "both be positive")]
    mean = lam / (alpha - 1.0) if alpha > 1 else None
    variance = (alpha * lam * lam
                / ((alpha - 1.0) ** 2 * (alpha - 2.0))
                if alpha > 2 else None)
    sd = math.sqrt(variance) if variance is not None else None
    median = lam * (2.0 ** (1.0 / alpha) - 1.0)
    mode = 0.0
    skewness = (2.0 * (1.0 + alpha) / (alpha - 3.0)
                * math.sqrt((alpha - 2.0) / alpha)
                if alpha > 3 else None)
    # Plain Pareto (type I, xm = lambda) values:
    # mean/median/mode are the Lomax ones + lambda.
    p_mean = (alpha * lam / (alpha - 1.0)
              if alpha > 1 else None)
    p_median = lam * 2.0 ** (1.0 / alpha)
    params = (f"shape alpha = {_fmt(alpha)}, "
              f"scale lambda = {_fmt(lam)}")

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, alpha, lam)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        pareto_cdf = (1.0 - (lam / x) ** alpha
                      if x >= lam else 0.0)
        pareto_survival = ((lam / x) ** alpha
                           if x >= lam else 1.0)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "a Lomax CDF is "
            "1 - (lambda/(lambda+x))^alpha "
            f"for x >= 0, here {params}",
            [(_density(x, alpha, lam)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a Lomax "
              "variable is continuous, so "
              "P(X = x) = 0 at every point"),
             (pareto_cdf
              if op in ("<=", "≤", "<") else None,
              "the plain Pareto CDF "
              "1 - (lambda/x)^alpha quoted -- "
              "the Lomax CDF is "
              "1 - (lambda/(lambda+x))^alpha, "
              "shifted to start at 0"),
             (pareto_survival
              if op in (">=", "≥", ">") else None,
              "the plain Pareto survival "
              "(lambda/x)^alpha quoted -- "
              "the Lomax survival is "
              "(lambda/(lambda+x))^alpha"),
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
                "is impossible: a Lomax "
                "mean lambda/(alpha-1) exists "
                f"only for alpha > 1, here {params} -- "
                "the right tail is too heavy, so "
                "the mean does not exist (the mode "
                "and median still do)"))
        else:
            _check(
                results, "wrong_mean", "the mean",
                raw, mean, claim, approx,
                "a Lomax mean is "
                "lambda/(alpha-1) (alpha > 1), "
                f"here {params}",
                [(p_mean,
                  "the plain Pareto mean "
                  "alpha*lambda/(alpha-1) quoted "
                  "as the mean -- the Lomax "
                  "mean is lambda/(alpha-1), "
                  "exactly lambda less, because "
                  "Lomax is Pareto shifted to 0"),
                 (lam / alpha,
                  "lambda/alpha quoted as the "
                  "mean -- the mean is "
                  "lambda/(alpha-1)"),
                 (lam if lam != mean else None,
                  "the scale lambda quoted as the "
                  "mean -- the mean is "
                  "lambda/(alpha-1)"),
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
                "a Lomax variance "
                "alpha*lambda^2/"
                "((alpha-1)^2*(alpha-2)) exists "
                f"only for alpha > 2, here {params} -- "
                "the right tail is too heavy, so "
                "the variance does not exist"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "a Lomax variance is "
                "alpha*lambda^2/"
                "((alpha-1)^2*(alpha-2)) "
                f"(alpha > 2), here {params}",
                [(sd,
                  "the standard deviation quoted "
                  "as the variance -- square it"),
                 ((lam / alpha) ** 2,
                  "(lambda/alpha)^2 quoted as "
                  "the variance -- that is an "
                  "exponential-style variance, "
                  "not the heavy-tailed Lomax one")])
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
                "a Lomax sd exists only for "
                "alpha > 2 (it is the square root "
                "of alpha*lambda^2/"
                f"((alpha-1)^2*(alpha-2))), here "
                f"{params} -- the right tail is "
                "too heavy, so the sd does not exist"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation",
                raw, sd, claim, approx,
                "a Lomax sd is the square root of "
                "alpha*lambda^2/"
                "((alpha-1)^2*(alpha-2)) "
                f"(alpha > 2), here {params}",
                [(variance,
                  "the variance quoted as the sd -- "
                  "take the square root"),
                 (mean if mean is not None
                  and mean != sd else None,
                  "the mean quoted as the sd -- "
                  "a Lomax sd is not its mean, "
                  "unlike an exponential")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, median, claim, approx,
            "a Lomax median is "
            "lambda*(2^(1/alpha)-1), "
            f"here {params}",
            [(p_median,
              "the plain Pareto median "
              "lambda*2^(1/alpha) quoted as "
              "the median -- the Lomax "
              "median is lambda*(2^(1/alpha)-1), "
              "exactly lambda less"),
             (mean if mean is not None
              and mean != median else None,
              "the mean quoted as the median"),
             (lam * math.log(2.0) / alpha,
              "lambda*ln2/alpha quoted as the "
              "median -- that is an "
              "exponential-style median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mode, claim, approx,
            "a Lomax mode is 0 (density falls "
            f"from x = 0), here {params}",
            [(lam,
              "the scale lambda quoted as the "
              "mode -- that is the plain "
              "Pareto mode (its minimum xm); "
              "the Lomax mode is 0"),
             (mean if mean is not None else None,
              "the mean quoted as the mode"),
             (median,
              "the median quoted as the mode")])
    if skewness_match is not None:
        raw = skewness_match.group("value")
        if skewness is None:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a finite skewness of "
                f"{_fmt(_num(raw))} is impossible: "
                "a Lomax skewness "
                "2*(1+alpha)/(alpha-3)*"
                "sqrt((alpha-2)/alpha) exists "
                f"only for alpha > 3, here {params} "
                "-- the right tail is too heavy, "
                "so the skewness does not exist"))
        else:
            _check(
                results, "wrong_skewness", "the skewness",
                raw, skewness, claim, approx,
                "a Lomax skewness is "
                "2*(1+alpha)/(alpha-3)*"
                "sqrt((alpha-2)/alpha) "
                f"(alpha > 3), here {params}",
                [(2.0,
                  "skewness 2 quoted -- that is "
                  "the exponential skewness; a "
                  "Lomax variable is far more "
                  "right-skewed"),
                 (0.0,
                  "zero skewness quoted -- a "
                  "Lomax variable is "
                  "right-skewed, never symmetric")])
    return results


def extract_lomax(content: str) -> list[dict]:
    """Stated Lomax claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_lomax(step.content)
        results.append({
            "step": step,
            "lomax_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def lomax(traces, *,
          agent_name: str | None = None,
          tag: str | None = None,
          limit: int = 10) -> dict:
    """Audit output steps for wrong Lomax maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in LOMAX_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "lomax_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["lomax_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["lomax_claims_checked"] += checked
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
                "lomax_claims_checked": checked,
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
        checked = agent["lomax_claims_checked"]
        by_agent.append({
            **agent, "lomax_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["lomax_error_rate"] is None,
        -(a["lomax_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_lomax_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_lomax_claims": steps_with_claims,
        "lomax_claims_checked": claims_checked,
        "lomax_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "lomax_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Lomax probability, mean, "
            "variance, standard-deviation, "
            "median, mode and skewness claims in "
            "output steps are recomputed from "
            "shape alpha and scale lambda stated "
            "with them (parameterization: density "
            "(alpha/lambda)*(1+x/lambda)^"
            "-(alpha+1), CDF "
            "1 - (lambda/(lambda+x))^alpha, "
            "x >= 0) -- shape alpha = 4, scale "
            "lambda = 2 has mean 0.6667, median "
            "0.3784, mode 0, P(X <= 2) = 0.9375 "
            "and P(X > 2) = 0.0625, not the "
            "plain Pareto mean 2.6667, median "
            "2.3784 or mode 2, and no finite "
            "variance at alpha <= 2, mean at "
            "alpha <= 1 or skewness at "
            "alpha <= 3, however grounded. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes the Lomax CDF "
            "1 - (lambda/(lambda+x))^alpha, so "
            "wrong Lomax maths passes judging "
            "whenever its numbers are grounded "
            "-- judge_passed=true on a worst "
            "step is exactly that case. Correct "
            "claims are counted, so the rate is "
            "null -- not zero -- when none was "
            "stated."),
    }
