"""Linear regression audit: slope is Sxy/Sxx, not r.

Simple-regression claims confuse the correlation with
the slope: "x values 1, 2, 3, 4 and 5, y values 2, 4,
5, 4 and 5, so the slope is 0.77" passes judging
whenever 0.77 is grounded, even though 0.77 is r; the
least-squares slope is Sxy/Sxx = 6/10 = 0.6, the
intercept is y-bar - slope*x-bar = 4 - 1.8 = 2.2 (the
line passes through (x-bar, y-bar)), R-squared is
r^2 = 0.6 -- not r -- and the prediction at x = 6 is
2.2 + 0.6*6 = 5.8.

This audit extracts stated slope, intercept,
correlation, R-squared and prediction claims from
output steps and recomputes them from the paired x
and y values stated in the same sentence:

- ``wrong_slope`` -- Sxy/Sxx; r (correlation quoted as
  slope), Sxy/Syy (the inverse regression, x on y)
  and Syy/Sxx are named traps.
- ``wrong_intercept`` -- y-bar - slope*x-bar; y-bar
  alone (line forced through the mean of y at x = 0)
  and y-bar + slope*x-bar (sign slip) are named traps.
- ``wrong_correlation`` -- r = Sxy/sqrt(Sxx*Syy);
  R-squared quoted as r is a named trap.
- ``wrong_r_squared`` -- r^2 in simple regression;
  r quoted as R-squared is a named trap.
- ``wrong_prediction`` -- intercept + slope*x at the
  stated x; slope*x alone (intercept dropped) and
  intercept alone are named traps.
- ``invalid_configuration`` -- fewer than 3 pairs,
  mismatched x/y lists, zero variance in x (Sxx = 0,
  slope undefined), or r / R-squared outside range.

Correct claims are counted too, so the error rate has
a denominator (``linear_regression_error_rate`` is
null when none was stated). Honest scope: simple
(one-predictor) least-squares regression with paired
x/y lists in one sentence; multiple, logistic,
polynomial and ridge/lasso sentences are skipped.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

LINEAR_REGRESSION_KINDS = (
    "wrong_slope",
    "wrong_intercept",
    "wrong_correlation",
    "wrong_r_squared",
    "wrong_prediction",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_LIST = rf"{_NUM}(?:\s*,\s*{_NUM})*(?:\s*,?\s+and\s+{_NUM})?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"multiple\s+(?:linear\s+)?regression|logistic|"
    r"polynomial|ridge|lasso|elastic\s*net|"
    r"multivariate|stepwise",
    re.IGNORECASE)
_X_RE = re.compile(
    r"\bx\s*(?:values?|data)?\s*(?:are|were|=|:)?\s*"
    rf"\[?\s*(?P<list>{_LIST})\s*\]?", re.IGNORECASE)
_Y_RE = re.compile(
    r"\by\s*(?:values?|data)?\s*(?:are|were|=|:)?\s*"
    rf"\[?\s*(?P<list>{_LIST})\s*\]?", re.IGNORECASE)
_SLOPE_RE = re.compile(
    r"\bslope\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_INTERCEPT_RE = re.compile(
    r"\bintercept\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_R2_RE = re.compile(
    r"(?:r[-\s]?squared|r²|r2|r\^2)\s*"
    r"(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_R_RE = re.compile(
    r"(?:correlation(?:\s+coefficient)?|\br)\s*"
    r"(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_PREDICT_RE = re.compile(
    r"(?:predicted\s+y|prediction|predicted\s+value|"
    r"y[-\s]?hat|ŷ)\s*(?:at|for|when)?\s*"
    rf"x\s*=\s*(?P<x>{_NUM})\s*"
    r"(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _parse_list(raw):
    return [_num(v) for v in re.findall(_NUM, raw)]


def _check(results, kind, label, raw, expected, claim,
           approx, workings, traps, percent=False):
    claimed = _num(raw.replace("%", "").strip())
    if percent:
        claimed /= 100.0
    tolerance = _tolerance(
        raw.replace("%", "").strip(), 1.0, expected, approx)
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


def _sentence_claims(sentence: str) -> list[dict]:
    if _SKIP_RE.search(sentence):
        return []
    x_match = _X_RE.search(sentence)
    y_match = _Y_RE.search(sentence)
    if x_match is None or y_match is None:
        return []
    if ("," not in x_match.group("list")
            or "," not in y_match.group("list")):
        return []  # a lone "x = 6" is a prediction point
    slope_match = _SLOPE_RE.search(sentence)
    intercept_match = _INTERCEPT_RE.search(sentence)
    r2_match = _R2_RE.search(sentence)
    # R-squared text also contains an "r"; only look for
    # a bare correlation claim outside that span.
    r_match = None
    for candidate in _R_RE.finditer(sentence):
        if r2_match and (r2_match.start() <= candidate.start()
                         < r2_match.end()):
            continue
        r_match = candidate
        break
    predict_match = _PREDICT_RE.search(sentence)
    if (slope_match is None and intercept_match is None
            and r2_match is None and r_match is None
            and predict_match is None):
        return []
    xs = _parse_list(x_match.group("list"))
    ys = _parse_list(y_match.group("list"))
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))

    def invalid(detail):
        return [_issue("invalid_configuration",
                       claim, detail)]

    if len(xs) != len(ys):
        return invalid(
            f"{_fmt(len(xs))} x values but "
            f"{_fmt(len(ys))} y values are stated: "
            "regression pairs each x with one y")
    if len(xs) < 3:
        return invalid(
            f"only {_fmt(len(xs))} paired points are "
            "stated: a line through 2 points fits "
            "perfectly by construction, so slope and "
            "R-squared say nothing")
    n = len(xs)
    x_bar = sum(xs) / n
    y_bar = sum(ys) / n
    sxx = sum((x - x_bar) ** 2 for x in xs)
    syy = sum((y - y_bar) ** 2 for y in ys)
    sxy = sum((x - x_bar) * (y - y_bar)
              for x, y in zip(xs, ys))
    if sxx == 0:
        return invalid(
            "every x value is the same, so Sxx = 0 "
            "and the slope Sxy/Sxx is undefined: x "
            "must vary to explain y")
    slope = sxy / sxx
    intercept = y_bar - slope * x_bar
    r_value = (sxy / math.sqrt(sxx * syy)
               if syy > 0 else 0.0)
    r_squared = r_value ** 2
    workings = (
        f"x-bar {_fmt(x_bar)}, y-bar {_fmt(y_bar)}, "
        f"Sxy = {_fmt(sxy)}, Sxx = {_fmt(sxx)}, "
        f"Syy = {_fmt(syy)}")
    results = []

    if slope_match is not None:
        _check(
            results, "wrong_slope", "the slope",
            slope_match.group("value"), slope, claim,
            approx,
            f"{workings}, slope = Sxy/Sxx",
            [(r_value,
              "r, the correlation -- slope = "
              "r * (SDy/SDx) = Sxy/Sxx, so r is the "
              "slope only when both SDs are equal"),
             (sxy / syy if syy else None,
              "Sxy/Syy, the inverse regression of x "
              "on y -- regressing y on x divides by "
              "Sxx"),
             (syy / sxx,
              "Syy/Sxx -- the numerator is the "
              "covariation Sxy, not the y spread "
              "Syy")])
    if intercept_match is not None:
        _check(
            results, "wrong_intercept", "the intercept",
            intercept_match.group("value"), intercept,
            claim, approx,
            f"{workings}, intercept = y-bar - "
            f"slope*x-bar = {_fmt(y_bar)} - "
            f"{_fmt(slope)}*{_fmt(x_bar)}",
            [(y_bar,
              "y-bar alone -- the line passes "
              "through (x-bar, y-bar), so the "
              "intercept is y-bar - slope*x-bar"),
             (y_bar + slope * x_bar,
              "y-bar + slope*x-bar, a sign slip -- "
              "the intercept subtracts slope*x-bar")])
    if r_match is not None:
        raw = r_match.group("value")
        claimed_r = _num(raw)
        if claimed_r < -1 or claimed_r > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a correlation of {_fmt(claimed_r)} "
                "is impossible: r lies between -1 "
                "and 1"))
        else:
            _check(
                results, "wrong_correlation",
                "the correlation r", raw, r_value,
                claim, approx,
                f"{workings}, r = Sxy/sqrt(Sxx*Syy)",
                [(r_squared,
                  "R-squared quoted as r -- r is its "
                  "signed square root in simple "
                  "regression"),
                 (slope,
                  "the slope quoted as r -- r is "
                  "unitless and bounded by 1, the "
                  "slope carries y-units per x-unit")])
    if r2_match is not None:
        raw = r2_match.group("value")
        claimed_r2 = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed_r2 /= 100.0
        if claimed_r2 < 0 or claimed_r2 > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"an R-squared of {_fmt(claimed_r2)} "
                "is impossible here: in simple "
                "regression it is r^2, between 0 "
                "and 1"))
        else:
            _check(
                results, "wrong_r_squared",
                "R-squared", raw, r_squared, claim,
                approx,
                f"{workings}, r = {_fmt(r_value)}, "
                "R-squared = r^2",
                [(r_value,
                  "r quoted as R-squared -- R-squared "
                  "is r squared, the share of y "
                  "variance explained")],
                percent="%" in raw)
    if predict_match is not None:
        x_at = _num(predict_match.group("x"))
        expected = intercept + slope * x_at
        _check(
            results, "wrong_prediction",
            f"the prediction at x = {_fmt(x_at)}",
            predict_match.group("value"), expected,
            claim, approx,
            f"intercept {_fmt(intercept)} + slope "
            f"{_fmt(slope)} * {_fmt(x_at)}",
            [(slope * x_at,
              "slope*x with the intercept dropped "
              "-- the prediction is intercept + "
              "slope*x"),
             (intercept,
              "the intercept alone -- that is the "
              "prediction only at x = 0")])
    return results


def extract_linear_regression(content: str) -> list[dict]:
    """Stated slope/intercept/r/R-squared/predictions."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step linear-regression issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_linear_regression(step.content)
        results.append({
            "step": step,
            "linear_regression_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def linear_regression(traces, *,
                      agent_name: str | None = None,
                      tag: str | None = None,
                      limit: int = 10) -> dict:
    """Audit output steps for wrong regression maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in LINEAR_REGRESSION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "linear_regression_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "linear_regression_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["linear_regression_claims_checked"] \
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
                "linear_regression_claims_checked": checked,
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
        checked = agent["linear_regression_claims_checked"]
        by_agent.append({
            **agent, "linear_regression_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["linear_regression_error_rate"] is None,
        -(a["linear_regression_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_linear_regression_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_linear_regression_claims":
            steps_with_claims,
        "linear_regression_claims_checked": claims_checked,
        "linear_regression_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "linear_regression_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated slope, intercept, correlation, "
            "R-squared and prediction claims in output "
            "steps are recomputed from the paired x/y "
            "values stated with them -- so x values 1, "
            "2, 3, 4 and 5 with y values 2, 4, 5, 4 "
            "and 5 give Sxy = 6, Sxx = 10, slope = "
            "0.6, intercept = 2.2, r = 0.775, "
            "R-squared = 0.6 and a prediction of 5.8 "
            "at x = 6, not slope = 0.77 (that is r). "
            "Multiple, logistic and polynomial "
            "regression are not parsed. The judge "
            "checks that numbers appear in evidence, "
            "never recomputes regression, so wrong "
            "regression maths passes judging whenever "
            "its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
