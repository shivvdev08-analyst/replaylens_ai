"""Half-logistic audit: folded logistic, X = |Logistic(0, s)|.

Scale s > 0, support x >= 0. Mean
2 s ln 2 (s = 2: 2.7726, not unfolded
logistic mean 0, not s), variance
s^2 (pi^2/3 - 4 ln^2 2) = 5.4722 (not
unfolded variance pi^2 s^2/3 = 13.1595,
which is E[X^2]), sd 2.3393, median
s ln 3 = 2.1972 (not 0), mode 0. CDF
P(X <= x) = tanh(x/(2s)) =
2*sigmoid(x/s) - 1, so P(X <= 2) =
0.4621 at s = 2, not unfolded
sigmoid(1) = 0.7311. Continuous:
P(X = x) = 0; density
(2/s) e^(-x/s)/(1+e^(-x/s))^2 (0.25 at
x = 0, s = 2) is not a point
probability. Sentence must say
half-logistic distribution/variable/
distributed and state scale s; bare
HalfLogistic(2) and conditional not
parsed; density claims not checked.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

HALF_LOGISTIC_KINDS = (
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
    r"\bhalf[-\s]*logistic(?:ally)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_SCALE_RE = re.compile(
    rf"(?:\bscale\s+)?(?-i:\bs\b)\s*"
    rf"(?:is|=|:)\s*(?P<value>{_NUM})|"
    rf"\bscale\s*(?:is|=|:)\s*"
    rf"(?P<value2>{_NUM})",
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


def _cdf(x: float, scale: float) -> float:
    """P(X <= x) = tanh(x/(2s)), x >= 0."""
    if x <= 0:
        return 0.0
    return math.tanh(x / (2.0 * scale))


def _density(x: float, scale: float) -> float:
    if x < 0:
        return 0.0
    e = math.exp(-x / scale)
    return (2.0 / scale) * e / (1.0 + e) ** 2


def _phi(z: float) -> float:
    """Unfolded logistic CDF sigmoid(z), the trap."""
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _prob(op, x, scale):
    # Continuous: < and <= agree, point mass 0.
    if op == "=":
        return 0.0
    if op in ("<=", "≤", "<"):
        return _cdf(x, scale)
    return 1.0 - _cdf(x, scale)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    scale_match = _SCALE_RE.search(sentence)
    if scale_match is None:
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
    scale = _num(scale_match.group("value") or scale_match.group("value2"))
    if scale <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"s = {_fmt(scale)} is impossible: "
            "a half-logistic scale s must be "
            "positive")]
    mean = 2.0 * scale * math.log(2.0)
    variance = scale ** 2 * (math.pi ** 2 / 3.0 - 4.0 * math.log(2.0) ** 2)
    sd = math.sqrt(variance)
    second = math.pi ** 2 * scale ** 2 / 3.0
    median = scale * math.log(3.0)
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
        expected = _prob(op, x, scale)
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
            "a half-logistic CDF is the folded "
            "logistic tanh(x/(2s)) = "
            "2*sigmoid(x/s) - 1 for x >= 0, here "
            f"s = {_fmt(scale)}",
            [(_density(x, scale) if op == "=" else None,
              "the density quoted as a point "
              "probability -- half-logistic is "
              "continuous, so P(X = x) = 0 however "
              "tall the density is"),
             (_phi(x / scale)
              if op in ("<=", "≤", "<") and x > 0
              else None,
              "the unfolded logistic CDF "
              "sigmoid(x/s) quoted -- folding "
              "counts the logistic mass between -x "
              "and x, so the CDF is "
              "2*sigmoid(x/s) - 1"),
             (1.0 - _phi(x / scale)
              if op in (">=", "≥", ">") and x > 0
              else None,
              "the unfolded logistic upper tail "
              "1 - sigmoid(x/s) quoted -- the "
              "folded tail also collects the mass "
              "below -x, so it is "
              "2*(1 - sigmoid(x/s))"),
             (0.0 if expected > 0 else None,
              "0 quoted -- every x > 0 carries "
              "some half-logistic mass below it, so "
              "this event has positive "
              "probability"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    # Every moment is finite: folding does
    # not change the logistic's tail.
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
                "a half-logistic is a folded logistic "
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
                "a half-logistic mean is "
                "2 s ln 2 -- folding the "
                "logistic at 0 moves the centre "
                f"above 0 -- here s = "
                f"{_fmt(scale)}"),
            "wrong_variance": (
                "a half-logistic variance is "
                "s^2*(pi^2/3 - 4 ln^2 2) -- E[X^2] "
                "minus mean^2 -- here s = "
                f"{_fmt(scale)}"),
            "wrong_standard_deviation": (
                "a half-logistic sd is "
                "s*sqrt(pi^2/3 - 4 ln^2 2), here "
                f"s = {_fmt(scale)}"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite, claim, approx, workings,
            [(0.0 if kind == "wrong_mean" else None,
              "0 quoted as the mean -- that is "
              "the unfolded logistic mean; folding "
              "|Logistic(0, s)| at 0 pushes the "
              "mean up to 2 s ln 2"),
             (scale if kind == "wrong_mean" else None,
              "s quoted as the mean -- s "
              "is the scale of the unfolded "
              "logistic, not the folded mean "
              "2 s ln 2"),
             (median if kind == "wrong_mean" else None,
              "the median quoted as the mean -- "
              "the right tail pulls the mean "
              "above the median"),
             (second
              if kind == "wrong_variance" else None,
              "pi^2 s^2/3 quoted as the variance -- "
              "that is the unfolded logistic "
              "variance and also E[X^2]; subtract "
              "mean^2 to get "
              "s^2*(pi^2/3 - 4 ln^2 2)"),
             (mean if kind == "wrong_variance"
              else None,
              "the mean quoted as the variance "
              "-- the variance is "
              "s^2*(pi^2/3 - 4 ln^2 2)"),
             (sd if kind == "wrong_variance"
              else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (median
              if kind == "wrong_variance" else None,
              "the median quoted as the variance "
              "-- the variance is "
              "s^2*(pi^2/3 - 4 ln^2 2)"),
             (scale
              if kind == "wrong_standard_deviation"
              else None,
              "s quoted as the standard "
              "deviation -- the unfolded "
              "logistic sd is pi s/sqrt(3); "
              "folding shrinks the sd to "
              "s*sqrt(pi^2/3 - 4 ln^2 2)"),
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
              "s*sqrt(pi^2/3 - 4 ln^2 2)")])
    if median_match is not None:
        raw = median_match.group("value")
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(claimed)} is "
                "impossible: half-logistic support "
                "starts at 0"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a half-logistic median is "
                "s ln 3 -- the folded CDF "
                "reaches 0.5 where the unfolded "
                "one reaches 0.75 -- here s "
                f"= {_fmt(scale)}",
                [(0.0,
                  "0 quoted as the median -- that "
                  "is the unfolded logistic median "
                  "(and the half-logistic mode); "
                  "half the folded mass sits above "
                  "s ln 3"),
                 (mean,
                  "the mean quoted as the median "
                  "-- the right tail pulls the "
                  "mean above the median"),
                 (scale,
                  "s quoted as the median -- "
                  "the median is s ln 3, "
                  "above s")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: half-logistic support "
                "starts at 0"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, mode, claim, approx,
                "a half-logistic mode is 0 -- the "
                "density peaks at the fold and "
                f"falls from there -- here s "
                f"= {_fmt(scale)}",
                [(mean,
                  "the mean quoted as the mode -- "
                  "the density peaks at 0, well "
                  "below the mean"),
                 (median,
                  "the median quoted as the mode "
                  "-- the density peaks at 0, "
                  "below the median"),
                 (scale,
                  "s quoted as the mode -- "
                  "s is the scale, not where "
                  "the density peaks; the mode "
                  "is 0")])
    return results


def extract_half_logistic(content: str) -> list[dict]:
    """Stated half-logistic claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_half_logistic(step.content)
        results.append({
            "step": step,
            "half_logistic_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def half_logistic(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong half-logistic maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in HALF_LOGISTIC_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "half_logistic_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["half_logistic_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["half_logistic_claims_checked"] += checked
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
                "half_logistic_claims_checked": checked,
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
        checked = agent["half_logistic_claims_checked"]
        by_agent.append({
            **agent, "half_logistic_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["half_logistic_error_rate"] is None,
        -(a["half_logistic_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_half_logistic_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_half_logistic_claims": steps_with_claims,
        "half_logistic_claims_checked": claims_checked,
        "half_logistic_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "half_logistic_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated half-logistic tail/point-"
            "probability, mean, variance, "
            "standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from scale s stated with "
            "them -- a half-logistic is a folded "
            "logistic, X = |Logistic(0, s)|, so "
            "s = 2 has mean "
            "2 s ln 2 = 2.7726, "
            "variance s^2*(pi^2/3 - 4 ln^2 2) = "
            "5.4722, median s ln 3 = "
            "2.1972, mode 0 and P(X <= 2) = "
            "tanh(0.5) = 0.4621, not the "
            "unfolded logistic mean 0, variance "
            "pi^2 s^2/3 = 13.1595, "
            "median 0 or CDF sigmoid(1) = 0.7311 "
            "-- folding doubles the density "
            "on x >= 0 and moves every summary "
            "except the mode. Conditional "
            "sentences are not parsed. The "
            "judge checks that numbers appear "
            "in evidence, never recomputes "
            "2 s ln 2, so wrong "
            "half-logistic maths passes judging "
            "whenever its numbers are "
            "grounded -- judge_passed=true on "
            "a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero "
            "-- when none was stated."),
    }
