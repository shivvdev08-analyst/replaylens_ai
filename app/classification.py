"""Classification audit: grounded numbers, wrong metric maths.

The judge checks whether an answer's numbers appear in the
evidence. It never divides one count by another. So with
TP = 80, FP = 20, FN = 40 and TN = 860, "the precision is
0.67" passes judging whenever those numbers are grounded --
even though precision is TP/(TP+FP) = 80/100 = 0.8, and
0.67 is the recall, TP/(TP+FN) = 80/120. Swapping precision
and recall, averaging them arithmetically for F1 instead of
taking the harmonic mean, and quoting accuracy on an
imbalanced set are the classic classification-report errors,
and they matter for every ML answer that reports a metric.

This audit extracts stated claims from output steps and
recomputes them from the confusion-matrix counts stated in
the same sentence:

- ``wrong_precision`` -- TP / (TP + FP): of everything the
  model called positive, how much really was.
- ``wrong_recall`` -- TP / (TP + FN) (sensitivity is the
  same quantity): of everything really positive, how much
  the model found.
- ``wrong_specificity`` -- TN / (TN + FP).
- ``wrong_accuracy`` -- (TP + TN) / (TP + FP + FN + TN).
- ``wrong_f1`` -- 2TP / (2TP + FP + FN), the harmonic mean
  of precision and recall, not their average; also checked
  from stated precision + recall when no counts are given.
- ``undefined_metric`` -- a zero denominator (no predicted
  positives makes precision undefined, not 0 or 1).
- ``impossible_metric`` -- a claimed metric outside
  0..1 (or 0%..100%), or a negative confusion count.

Percent and decimal forms are both read ("80%" = 0.8).
Rounding to the decimal places stated is honoured; an
explicitly approximate claim ("about 0.8") gets a 5%
tolerance. Correct claims are counted too, so the error
rate has a denominator: an agent that never states a
checkable claim has none checked, not a perfect score
(``classification_error_rate`` is null then).

Honest scope: only explicit forms stating the counts a
metric needs (or precision + recall for F1) and the claimed
metric in one sentence are recomputed. Macro/micro/weighted
averages, ROC-AUC, per-class tables without counts, and
spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
CLASSIFICATION_KINDS = (
    "wrong_precision", "wrong_recall", "wrong_specificity",
    "wrong_accuracy", "wrong_f1", "undefined_metric",
    "impossible_metric")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)"

_COUNT_LABELS = {
    "tp": r"(?:TP|true\s+positives?)",
    "fp": r"(?:FP|false\s+positives?)",
    "fn": r"(?:FN|false\s+negatives?)",
    "tn": r"(?:TN|true\s+negatives?)",
}

_METRIC_RE = re.compile(
    r"\b(?P<metric>precision|recall|sensitivity|specificity|"
    r"accuracy|f1(?:\s*[- ]?score)?)\s*"
    r"(?:=|is|equals?|of|:)?\s*"
    rf"(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})\s*(?P<pct>%|percent)?",
    re.IGNORECASE)

# Which counts each metric needs, and how it is computed.
_NEEDS = {
    "precision": ("tp", "fp"),
    "recall": ("tp", "fn"),
    "specificity": ("tn", "fp"),
    "accuracy": ("tp", "fp", "fn", "tn"),
    "f1": ("tp", "fp", "fn"),
}
_FORMULA = {
    "precision": "TP/(TP+FP)",
    "recall": "TP/(TP+FN)",
    "specificity": "TN/(TN+FP)",
    "accuracy": "(TP+TN)/(TP+FP+FN+TN)",
    "f1": "2TP/(2TP+FP+FN)",
}


def _counts(sentence: str) -> dict[str, float]:
    """Confusion counts stated as 'TP = 80' or '80 true positives'."""
    found: dict[str, float] = {}
    for key, label in _COUNT_LABELS.items():
        match = re.search(
            rf"\b{label}\s*(?:=|is|equals?|of|:)\s*({_NUM})",
            sentence, re.IGNORECASE)
        if match is None:
            match = re.search(
                rf"\b({_NUM})\s+{label}\b", sentence, re.IGNORECASE)
        if match is not None:
            found[key] = float(match.group(1).replace(",", ""))
    return found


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
        tolerance = max(abs(expected) * 0.05, 0.01)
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


def _expected(metric: str, c: dict[str, float]):
    """(value, denominator) -- value None when undefined."""
    if metric == "precision":
        num, den = c["tp"], c["tp"] + c["fp"]
    elif metric == "recall":
        num, den = c["tp"], c["tp"] + c["fn"]
    elif metric == "specificity":
        num, den = c["tn"], c["tn"] + c["fp"]
    elif metric == "accuracy":
        num = c["tp"] + c["tn"]
        den = c["tp"] + c["fp"] + c["fn"] + c["tn"]
    else:  # f1
        num, den = 2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]
    return (num / den if den else None), den


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    counts = _counts(sentence)
    results: list[dict] = []

    negative = [k.upper() for k, v in counts.items() if v < 0]

    # Stated precision/recall values, for F1-from-P/R when the
    # counts F1 needs are not all present.
    stated: dict[str, float] = {}
    for match in _METRIC_RE.finditer(sentence):
        name = match.group("metric").lower()
        if name in ("precision", "recall", "sensitivity"):
            value = float(match.group("claimed").replace(",", ""))
            if match.group("pct"):
                value /= 100
            stated.setdefault(
                "recall" if name == "sensitivity" else name, value)

    for match in _METRIC_RE.finditer(sentence):
        name = match.group("metric").lower()
        metric = ("recall" if name == "sensitivity"
                  else "f1" if name.startswith("f1") else name)
        label = "F1" if metric == "f1" else metric
        raw = match.group("claimed")
        is_pct = bool(match.group("pct"))
        approx = bool(match.group("approx"))
        claimed = float(raw.replace(",", ""))
        if is_pct:
            claimed /= 100

        if negative:
            results.append({
                "kind": "impossible_metric", "claim": claim,
                "detail": f"{label} cannot be computed from a "
                          f"negative count ({', '.join(negative)}); "
                          f"confusion counts are never negative"})
            continue
        if claimed < 0 or claimed > 1:
            shown = f"{_fmt(claimed * 100)}%" if is_pct else _fmt(claimed)
            results.append({
                "kind": "impossible_metric", "claim": claim,
                "detail": f"{label} is a share between 0 and 1 "
                          f"(0% to 100%), so {shown} is impossible"})
            continue

        needs = _NEEDS[metric]
        if all(k in counts for k in needs):
            expected, den = _expected(metric, counts)
            counts_text = ", ".join(
                f"{k.upper()} = {_fmt(counts[k])}" for k in needs)
            if expected is None:
                results.append({
                    "kind": "undefined_metric", "claim": claim,
                    "detail": f"{label} = {_FORMULA[metric]} is "
                              f"undefined here ({counts_text}: "
                              f"denominator 0), not "
                              f"{_fmt(claimed)}"})
                continue
            if _matches(raw, is_pct, claimed, expected, approx):
                results.append({"kind": None, "claim": claim})
            else:
                results.append({
                    "kind": f"wrong_{metric}", "claim": claim,
                    "detail": f"{label} = {_FORMULA[metric]} with "
                              f"{counts_text} is {_fmt(expected)} "
                              f"({_fmt(expected * 100)}%), not "
                              f"{_fmt(claimed)}"})
            continue

        # F1 from stated precision + recall (harmonic mean).
        if metric == "f1" and "precision" in stated \
                and "recall" in stated:
            p, r = stated["precision"], stated["recall"]
            if p + r == 0:
                results.append({
                    "kind": "undefined_metric", "claim": claim,
                    "detail": "F1 is undefined when precision and "
                              "recall are both 0 (harmonic mean "
                              f"divides by P+R), not {_fmt(claimed)}"})
                continue
            expected = 2 * p * r / (p + r)
            if _matches(raw, is_pct, claimed, expected, approx):
                results.append({"kind": None, "claim": claim})
            else:
                results.append({
                    "kind": "wrong_f1", "claim": claim,
                    "detail": f"F1 is the harmonic mean "
                              f"2PR/(P+R) of precision {_fmt(p)} "
                              f"and recall {_fmt(r)}, which is "
                              f"{_fmt(expected)}, not "
                              f"{_fmt(claimed)} (the plain average "
                              f"would be {_fmt((p + r) / 2)})"})
        # Otherwise the sentence does not state what this
        # metric needs; it is not a checkable claim.
    return results


def extract_classification(content: str) -> list[dict]:
    """Stated classification-metric claims in one output, checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step classification issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_classification(step.content)
        results.append({
            "step": step,
            "classification_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def classification(traces, *, agent_name: str | None = None,
                   tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated classification metrics."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in CLASSIFICATION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "classification_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["classification_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["classification_claims_checked"]
                agent["classification_claims_checked"] += result[
                    "classification_claims_checked"]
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
                "classification_claims_checked": result[
                    "classification_claims_checked"],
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
        checked = agent["classification_claims_checked"]
        by_agent.append({**agent, "classification_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["classification_error_rate"] is None,
        -(a["classification_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_classification_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_classification_claims": steps_with_claims,
        "classification_claims_checked": claims_checked,
        "classification_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "classification_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated precision/recall/specificity/accuracy/F1 "
            "claims in output steps are recomputed from the "
            "confusion counts stated with them: with TP = 80, "
            "FP = 20 and FN = 40, precision is TP/(TP+FP) = "
            "0.8 and recall is TP/(TP+FN) = 0.667 -- quoting "
            "one for the other is the classic swap. F1 is the "
            "harmonic mean 2PR/(P+R), not the plain average. "
            "The judge checks that numbers appear in evidence, "
            "never divides one count by another, so a wrong "
            "metric passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst step is "
            "exactly that case. A metric with a zero "
            "denominator is undefined, not 0 or 1. Rounding "
            "to the stated decimal places is honoured. "
            "Correct claims are counted, so the rate is null "
            "-- not zero -- when none was stated. Macro/micro "
            "averages and ROC-AUC are not parsed."),
    }
