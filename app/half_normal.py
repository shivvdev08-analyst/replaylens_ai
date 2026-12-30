"""Half-normal audit: folded normal, X = |N(0, sigma^2)|.

A half-normal variable is the absolute
value of a centred normal: fold the
negative half over onto the positive, so
support is x >= 0 and the density doubles
on x >= 0. Scale sigma > 0. Folding moves
the centre: the mean is
sigma*sqrt(2/pi) -- sigma = 2 gives
1.5958, not the unfolded normal mean 0
and not sigma itself -- the variance is
sigma^2*(1 - 2/pi) = 1.4535 (not the
unfolded variance sigma^2 = 4, which is
also E[X^2], not the variance), sd
1.2056 (not sigma), median
sigma*0.6745 = 1.349 (not 0), mode 0
(the density peaks at the fold, not at
the mean). The CDF is
P(X <= x) = erf(x/(sigma*sqrt(2)))
= 2*Phi(x/sigma) - 1 for x >= 0, so
P(X <= 2) = 0.6827 at sigma = 2, not the
unfolded normal Phi(1) = 0.8413 -- the
folded mass below x is the normal mass
between -x and x. It is continuous, so
P(X = x) = 0 for every x; the density
sqrt(2/pi)/sigma * exp(-x^2/(2 sigma^2))
(0.3989 at x = 0, sigma = 2) is not a
point probability. "Half-normal
distribution with sigma = 2, so the mean
is 0" passes judging whenever 0 is
grounded.

This audit extracts stated tail/point-
probability, mean, variance, standard-
deviation, median and mode claims and
recomputes them from sigma stated in the
same sentence. Kinds: wrong_probability,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(sigma <= 0, probability outside [0, 1],
negative variance/sd/median/mode --
support starts at 0). Correct claims are
counted, so the rate is null when none
stated. Honest scope: sentence must say
"half-normal distribution" (or
variable/distributed) and state sigma
(or the Greek letter) with the claim --
a bare HalfNormal(2) is not parsed,
conditional sentences are not parsed,
and density claims are not checked.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

HALF_NORMAL_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_median", "wrong_mode",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional",
    re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bhalf[-\s]*normal(?:ly)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_SIGMA_RE = re.compile(
    rf"(?:\bsigma\b|σ)\s*(?:is|=|:)\s*"
    rf"(?P<value>{_NUM})",
    re.IGNORECASE)
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*\+?"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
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

# sqrt(2) * erfinv(0.5): the standard
# normal 75th percentile, since the
# folded CDF reaches 0.5 where the
# unfolded one reaches 0.75.
_MEDIAN_FACTOR = 0.6744897501960817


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
    if not approx and kind in (
            "wrong_probability", "wrong_median",
            "wrong_mode"):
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


def _cdf(x: float, sigma: float) -> float:
    """P(X <= x) = erf(x/(sigma sqrt(2))), x >= 0."""
    if x <= 0:
        return 0.0
    return math.erf(x / (sigma * math.sqrt(2.0)))


def _density(x: float, sigma: float) -> float:
    if x < 0:
        return 0.0
    return (math.sqrt(2.0 / math.pi) / sigma
            * math.exp(-x ** 2 / (2.0 * sigma ** 2)))


def _phi(z: float) -> float:
    """Standard normal CDF, the unfolded trap."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _prob(op, x, sigma):
    # Continuous: < and <= agree, point mass 0.
    if op == "=":
        return 0.0
    if op in ("<=", "≤", "<"):
        return _cdf(x, sigma)
    return 1.0 - _cdf(x, sigma)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    sigma_match = _SIGMA_RE.search(sentence)
    if sigma_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    sigma = _num(sigma_match.group("value"))
    if sigma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"sigma = {_fmt(sigma)} is impossible: "
            "a half-normal scale sigma must be "
            "positive")]
    mean = sigma * math.sqrt(2.0 / math.pi)
    variance = sigma ** 2 * (1.0 - 2.0 / math.pi)
    sd = math.sqrt(variance)
    second = sigma ** 2
    median = sigma * _MEDIAN_FACTOR
    mode = 0.0

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, sigma)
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
            "a half-normal CDF is the folded "
            "normal erf(x/(sigma*sqrt(2))) = "
            "2*Phi(x/sigma) - 1 for x >= 0, here "
            f"sigma = {_fmt(sigma)}",
            [(_density(x, sigma) if op == "=" else None,
              "the density quoted as a point "
              "probability -- half-normal is "
              "continuous, so P(X = x) = 0 however "
              "tall the density is"),
             (_phi(x / sigma)
              if op in ("<=", "≤", "<") and x > 0
              else None,
              "the unfolded normal CDF "
              "Phi(x/sigma) quoted -- folding "
              "counts the normal mass between -x "
              "and x, so the CDF is "
              "2*Phi(x/sigma) - 1"),
             (1.0 - _phi(x / sigma)
              if op in (">=", "≥", ">") and x > 0
              else None,
              "the unfolded normal upper tail "
              "1 - Phi(x/sigma) quoted -- the "
              "folded tail also collects the mass "
              "below -x, so it is "
              "2*(1 - Phi(x/sigma))"),
             (0.0 if expected > 0 else None,
              "0 quoted -- every x > 0 carries "
              "some half-normal mass below it, so "
              "this event has positive "
              "probability"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    # Every moment is finite: folding does
    # not change the normal's light tail.
    for match, kind, label, finite in (
            (mean_match, "wrong_mean", "mean", mean),
            (variance_match, "wrong_variance",
             "variance", variance),
            (sd_match, "wrong_standard_deviation",
             "standard deviation", sd)):
        if match is None:
            continue
        if match.group("infinite"):
            results.append(_issue(
                kind, claim,
                f"the {label} is not infinite: "
                "a half-normal is a folded normal "
                "with a light tail, so every "
                f"moment is finite -- the {label} "
                f"equals {_fmt(finite)}"))
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if kind in ("wrong_variance",
                    "wrong_standard_deviation") \
                and claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a {label} of {_fmt(claimed)} is "
                f"impossible: the {label} is "
                f"{_fmt(finite)}, never negative"))
            continue
        workings = {
            "wrong_mean": (
                "a half-normal mean is "
                "sigma*sqrt(2/pi) -- folding the "
                "normal at 0 moves the centre "
                f"above 0 -- here sigma = "
                f"{_fmt(sigma)}"),
            "wrong_variance": (
                "a half-normal variance is "
                "sigma^2*(1 - 2/pi) -- E[X^2] "
                "minus mean^2 -- here sigma = "
                f"{_fmt(sigma)}"),
            "wrong_standard_deviation": (
                "a half-normal sd is "
                "sigma*sqrt(1 - 2/pi), here "
                f"sigma = {_fmt(sigma)}"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite, claim, approx, workings,
            [(0.0 if kind == "wrong_mean" else None,
              "0 quoted as the mean -- that is "
              "the unfolded normal mean; folding "
              "|N(0, sigma^2)| at 0 pushes the "
              "mean up to sigma*sqrt(2/pi)"),
             (sigma if kind == "wrong_mean" else None,
              "sigma quoted as the mean -- sigma "
              "is the scale of the unfolded "
              "normal, not the folded mean "
              "sigma*sqrt(2/pi)"),
             (median if kind == "wrong_mean" else None,
              "the median quoted as the mean -- "
              "the right tail pulls the mean "
              "above the median"),
             (second
              if kind == "wrong_variance" else None,
              "sigma^2 quoted as the variance -- "
              "that is the unfolded normal "
              "variance and also E[X^2]; subtract "
              "mean^2 to get "
              "sigma^2*(1 - 2/pi)"),
             (mean if kind == "wrong_variance"
              else None,
              "the mean quoted as the variance "
              "-- the variance is "
              "sigma^2*(1 - 2/pi)"),
             (sd if kind == "wrong_variance"
              else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (median
              if kind == "wrong_variance" else None,
              "the median quoted as the variance "
              "-- the variance is "
              "sigma^2*(1 - 2/pi)"),
             (sigma
              if kind == "wrong_standard_deviation"
              else None,
              "sigma quoted as the standard "
              "deviation -- that is the unfolded "
              "normal sd (and sqrt(E[X^2])); "
              "folding shrinks the sd to "
              "sigma*sqrt(1 - 2/pi)"),
             (variance
              if kind == "wrong_standard_deviation"
              else None,
              "the variance quoted as the "
              "standard deviation -- the sd is "
              "its square root"),
             (mean
              if kind == "wrong_standard_deviation"
              else None,
              "the mean quoted as the standard "
              "deviation -- the sd is "
              "sigma*sqrt(1 - 2/pi)")])
    if median_match is not None:
        raw = median_match.group("value")
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(claimed)} is "
                "impossible: half-normal support "
                "starts at 0"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a half-normal median is "
                "sigma*0.6745 -- the folded CDF "
                "reaches 0.5 where the unfolded "
                f"one reaches 0.75 -- here sigma "
                f"= {_fmt(sigma)}",
                [(0.0,
                  "0 quoted as the median -- that "
                  "is the unfolded normal median "
                  "(and the half-normal mode); "
                  "half the folded mass sits above "
                  "sigma*0.6745"),
                 (mean,
                  "the mean quoted as the median "
                  "-- the right tail pulls the "
                  "mean above the median"),
                 (sigma,
                  "sigma quoted as the median -- "
                  "the median is sigma*0.6745, "
                  "below sigma")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: half-normal support "
                "starts at 0"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, mode, claim, approx,
                "a half-normal mode is 0 -- the "
                "density peaks at the fold and "
                f"falls from there -- here sigma "
                f"= {_fmt(sigma)}",
                [(mean,
                  "the mean quoted as the mode -- "
                  "the density peaks at 0, well "
                  "below the mean"),
                 (median,
                  "the median quoted as the mode "
                  "-- the density peaks at 0, "
                  "below the median"),
                 (sigma,
                  "sigma quoted as the mode -- "
                  "sigma is the scale, not where "
                  "the density peaks; the mode "
                  "is 0")])
    return results


def extract_half_normal(content: str) -> list[dict]:
    """Stated half-normal claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_half_normal(step.content)
        results.append({
            "step": step,
            "half_normal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def half_normal(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong half-normal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in HALF_NORMAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "half_normal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["half_normal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["half_normal_claims_checked"] += checked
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
                "half_normal_claims_checked": checked,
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
        checked = agent["half_normal_claims_checked"]
        by_agent.append({
            **agent, "half_normal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["half_normal_error_rate"] is None,
        -(a["half_normal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_half_normal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_half_normal_claims": steps_with_claims,
        "half_normal_claims_checked": claims_checked,
        "half_normal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "half_normal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated half-normal tail/point-"
            "probability, mean, variance, "
            "standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from sigma stated with "
            "them -- a half-normal is a folded "
            "normal, X = |N(0, sigma^2)|, so "
            "sigma = 2 has mean "
            "sigma*sqrt(2/pi) = 1.5958, "
            "variance sigma^2*(1 - 2/pi) = "
            "1.4535, median sigma*0.6745 = "
            "1.349, mode 0 and P(X <= 2) = "
            "erf(1/sqrt(2)) = 0.6827, not the "
            "unfolded normal mean 0, variance "
            "sigma^2 = 4, sd sigma = 2, "
            "median 0 or CDF Phi(1) = 0.8413 "
            "-- folding doubles the density "
            "on x >= 0 and moves every summary "
            "except the mode. Conditional "
            "sentences are not parsed. The "
            "judge checks that numbers appear "
            "in evidence, never recomputes "
            "sigma*sqrt(2/pi), so wrong "
            "half-normal maths passes judging "
            "whenever its numbers are "
            "grounded -- judge_passed=true on "
            "a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero "
            "-- when none was stated."),
    }
