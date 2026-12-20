"""Regression-metrics audit: grounded numbers, wrong error maths.

The judge checks whether an answer's numbers appear in the
evidence. It never squares, averages or square-roots errors.
So with errors 2, -1 and 3, "the RMSE is 2.0" passes judging
whenever those numbers are grounded -- even though 2 is the
MAE, (2+1+3)/3, while RMSE is sqrt((4+1+9)/3) = 2.16.
Quoting MAE as RMSE (or MSE, in squared units, as either),
and quoting an R-squared above 1, are the classic
regression-report errors, and they matter for every ML
answer that reports how well a model predicts a number.

This audit extracts stated claims from output steps and
recomputes them from the errors, or the actual/predicted
values, stated in the same sentence:

- ``wrong_mae`` -- mean of |error|: typical miss size.
- ``wrong_mse`` -- mean of error squared: squared units,
  punishes big misses hardest.
- ``wrong_rmse`` -- sqrt(MSE): back in the target's units,
  always >= MAE, equal only when every |error| is the same;
  also checked against a stated MSE when no errors are given.
- ``wrong_r_squared`` -- 1 - SS_res/SS_tot from actual and
  predicted values; negative is allowed (worse than always
  predicting the mean), above 1 is not.
- ``undefined_metric`` -- R-squared when every actual value
  is identical (SS_tot = 0, nothing to explain).
- ``impossible_metric`` -- a negative MAE/MSE/RMSE, or an
  R-squared above 1 (100%).

R-squared percent and decimal forms are both read. Rounding
to the decimal places stated is honoured; an explicitly
approximate claim ("about 2.2") gets a 5% tolerance. Correct
claims are counted too, so the error rate has a denominator:
an agent that never states a checkable claim has none
checked, not a perfect score (``regression_error_rate`` is
null then).

Honest scope: only explicit forms stating the errors (or
actual + predicted values, or MSE for RMSE) and the claimed
metric in one sentence are recomputed. Adjusted R-squared,
MAPE, per-fold tables without the underlying values, and
spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
REGRESSION_KINDS = (
    "wrong_mae", "wrong_mse", "wrong_rmse",
    "wrong_r_squared", "undefined_metric",
    "impossible_metric")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)"
# List items take no thousands separators: a comma there is
# the separator, so "2, -1, 3" must not read as one number.
_ITEM = r"-?\d+(?:\.\d+)?"
_LIST = rf"{_ITEM}(?:\s*,\s*{_ITEM})*(?:\s+and\s+{_ITEM})?"

_METRIC_RE = re.compile(
    r"\b(?P<metric>rmse|root\s+mean\s+squared\s+error|"
    r"mae|mean\s+absolute\s+error|"
    r"mse|mean\s+squared\s+error|"
    r"r[\s\-]?squared|r²|r2|"
    r"coefficient\s+of\s+determination)\b\s*"
    r"(?:=|is|equals?|of|:)?\s*"
    rf"(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})\s*(?P<pct>%|percent)?",
    re.IGNORECASE)


def _metric_name(raw: str) -> str:
    name = " ".join(raw.lower().split())
    if name in ("rmse", "root mean squared error"):
        return "rmse"
    if name in ("mae", "mean absolute error"):
        return "mae"
    if name in ("mse", "mean squared error"):
        return "mse"
    return "r_squared"


_LABEL = {"mae": "MAE", "mse": "MSE", "rmse": "RMSE",
          "r_squared": "R-squared"}


def _stated_list(sentence: str, labels: str) -> list[float] | None:
    match = re.search(
        rf"\b(?:{labels})(?:\s+values?)?\s*"
        rf"(?:=|are|is|:)?\s*\[?\s*({_LIST})\s*\]?",
        sentence, re.IGNORECASE)
    if match is None:
        return None
    return [float(part.replace(",", ""))
            for part in re.findall(_NUM, match.group(1))]


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e18:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _matches(raw: str, is_pct: bool, claimed: float,
             expected: float, approx: bool) -> bool:
    if approx:
        tolerance = max(abs(expected) * 0.05, 0.01) + 1e-9
    elif "." in raw:
        places = len(raw.split(".", 1)[1].strip())
        tolerance = 0.5 * 10 ** -places + 1e-12
        if is_pct:
            tolerance /= 100
    elif is_pct:
        tolerance = 0.005 + 1e-12
    else:
        tolerance = 0.5 + 1e-12
    return abs(claimed - expected) <= tolerance


def _expected(metric: str, errors: list[float],
              actual: list[float] | None):
    """(value, basis text) -- value None when undefined."""
    n = len(errors)
    listed = ", ".join(_fmt(e) for e in errors)
    if metric == "mae":
        return (sum(abs(e) for e in errors) / n,
                f"mean |error| of errors {listed}")
    mse = sum(e * e for e in errors) / n
    if metric == "mse":
        return mse, f"mean squared error of errors {listed}"
    if metric == "rmse":
        return math.sqrt(mse), f"sqrt(MSE) for errors {listed}"
    # r_squared needs the actual values, not just errors.
    if actual is None:
        return "skip", ""
    mean = sum(actual) / len(actual)
    ss_tot = sum((a - mean) ** 2 for a in actual)
    if ss_tot == 0:
        return None, (f"every actual value is {_fmt(mean)}, "
                      f"so SS_tot = 0")
    ss_res = sum(e * e for e in errors)
    return 1 - ss_res / ss_tot, (
        f"1 - SS_res/SS_tot = 1 - {_fmt(ss_res)}/{_fmt(ss_tot)}")


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    errors = _stated_list(sentence, r"errors?|residuals?")
    actual = _stated_list(sentence, r"actual|true|observed")
    predicted = _stated_list(sentence, r"predicted|predictions?")
    if errors is None and actual and predicted \
            and len(actual) == len(predicted):
        errors = [a - p for a, p in zip(actual, predicted)]
    if errors is not None and not errors:
        errors = None

    # A stated MSE, for checking RMSE = sqrt(MSE) when the
    # sentence gives no errors to recompute from.
    stated_mse = None
    for match in _METRIC_RE.finditer(sentence):
        if _metric_name(match.group("metric")) == "mse" \
                and not match.group("pct"):
            stated_mse = float(
                match.group("claimed").replace(",", ""))
            break

    results: list[dict] = []
    for match in _METRIC_RE.finditer(sentence):
        metric = _metric_name(match.group("metric"))
        label = _LABEL[metric]
        raw = match.group("claimed")
        is_pct = bool(match.group("pct"))
        approx = bool(match.group("approx"))
        claimed = float(raw.replace(",", ""))
        if is_pct and metric != "r_squared":
            continue  # a percent MAE/MSE/RMSE is not checkable
        if is_pct:
            claimed /= 100

        if metric != "r_squared" and claimed < 0:
            results.append({
                "kind": "impossible_metric", "claim": claim,
                "detail": f"{label} is an average of absolute or "
                          f"squared errors, so it is never "
                          f"negative; {_fmt(claimed)} is "
                          f"impossible"})
            continue
        if metric == "r_squared" and claimed > 1:
            shown = (f"{_fmt(claimed * 100)}%" if is_pct
                     else _fmt(claimed))
            results.append({
                "kind": "impossible_metric", "claim": claim,
                "detail": f"R-squared is at most 1 (100%) -- it "
                          f"can go negative when a model is "
                          f"worse than predicting the mean, but "
                          f"{shown} is impossible"})
            continue

        if errors:
            expected, basis = _expected(metric, errors, actual)
            if expected == "skip":
                continue
            if expected is None:
                results.append({
                    "kind": "undefined_metric", "claim": claim,
                    "detail": f"{label} is undefined here "
                              f"({basis}), not {_fmt(claimed)}"})
                continue
        elif metric == "rmse" and stated_mse is not None \
                and stated_mse >= 0:
            expected = math.sqrt(stated_mse)
            basis = f"sqrt of the stated MSE {_fmt(stated_mse)}"
        else:
            continue  # nothing stated to recompute this from

        if _matches(raw, is_pct, claimed, expected, approx):
            results.append({"kind": None, "claim": claim})
        else:
            results.append({
                "kind": f"wrong_{metric}", "claim": claim,
                "detail": f"{label} ({basis}) is "
                          f"{_fmt(expected)}, not "
                          f"{_fmt(claimed)}"})
    return results


def extract_regression_metrics(content: str) -> list[dict]:
    """Stated regression-metric claims in one output, checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step regression-metric issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_regression_metrics(step.content)
        results.append({
            "step": step,
            "regression_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def regression_metrics(traces, *, agent_name: str | None = None,
                       tag: str | None = None,
                       limit: int = 10) -> dict:
    """Audit output steps for wrong stated regression metrics."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in REGRESSION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "regression_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["regression_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["regression_claims_checked"]
                agent["regression_claims_checked"] += result[
                    "regression_claims_checked"]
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
                "regression_claims_checked": result[
                    "regression_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with a wrong metric is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["regression_claims_checked"]
        by_agent.append({**agent, "regression_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["regression_error_rate"] is None,
        -(a["regression_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_regression_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_regression_claims": steps_with_claims,
        "regression_claims_checked": claims_checked,
        "regression_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "regression_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated MAE/MSE/RMSE/R-squared claims in output "
            "steps are recomputed from the errors (or actual "
            "and predicted values) stated with them: with "
            "errors 2, -1 and 3, MAE is 2, MSE is 4.667 and "
            "RMSE is sqrt(MSE) = 2.16 -- quoting one for "
            "another is the classic swap, and RMSE is always "
            "at least MAE. R-squared is 1 - SS_res/SS_tot: it "
            "can go negative (worse than predicting the mean) "
            "but never above 1, and it is undefined when "
            "every actual value is identical. The judge "
            "checks that numbers appear in evidence, never "
            "squares or averages errors, so a wrong metric "
            "passes judging whenever its numbers are grounded "
            "-- judge_passed=true on a worst step is exactly "
            "that case. Rounding to the stated decimal places "
            "is honoured. Correct claims are counted, so the "
            "rate is null -- not zero -- when none was stated. "
            "Adjusted R-squared and MAPE are not parsed."),
    }
