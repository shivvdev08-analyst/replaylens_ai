"""Calibration audit: a confident probability is not a
calibrated one.

Ranking metrics (ROC/PR AUC) say nothing about whether
"85% confident" means right 85% of the time, and the
classic calibration reporting errors are quoting the sum
of squared errors as the Brier score (forgetting the
mean), quoting log loss in bits as nats, and quoting the
mean absolute error as ECE: "predicted probabilities
[0.85, 0.82, 0.15, 0.12, 0.18], labels [1, 0, 0, 0, 0],
so the Brier score is 0.764" passes judging whenever
0.764 is grounded, even though 0.764 is the un-divided
sum; the Brier score is 0.153, log loss 0.473 nats and
ECE (10 equal-width bins) 0.224.

This audit extracts stated claims from output steps and
recomputes them from the predicted-probability and label
lists stated in the same sentence (only sentences in a
Brier / log-loss / ECE context):

- ``wrong_brier_score`` -- mean squared error
  mean((p - y)^2). The un-divided sum, MAE, RMSE, log
  loss and ECE named as traps.
- ``wrong_log_loss`` -- mean negative log-likelihood in
  nats, -mean(y ln p + (1-y) ln(1-p)); a confidently
  wrong p of exactly 0 or 1 makes it infinite, not a
  large finite number. Bits (base-2), Brier and ECE
  named as traps.
- ``wrong_ece`` -- expected calibration error over
  equal-width bins (10 by default, or the stated bin
  count): sum over bins of (bin share) x |accuracy -
  mean confidence|. MAE, maximum calibration error and
  the unweighted bin average named as traps.
- ``invalid_configuration`` -- a probability outside
  [0, 1], a label that is not 0/1, mismatched or empty
  lists, or a claimed Brier/ECE outside [0, 1] / log
  loss below 0.

Correct claims are counted too, so the error rate has a
denominator (``calibration_error_rate`` is null when
none was stated). Honest scope: probability/label lists
stated in one sentence; multi-class Brier/log loss and
equal-count (quantile) binning are not parsed. "About"
widens tolerance to 5%; otherwise tolerance is half a
unit of the last decimal shown. Percentages are
accepted.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

CALIBRATION_KINDS = (
    "wrong_brier_score",
    "wrong_log_loss",
    "wrong_ece",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"brier|log[\s-]?loss|logarithmic\s+loss|"
    r"expected\s+calibration\s+error|\bECE\b|calibration",
    re.IGNORECASE)
_CLAIM_RE = re.compile(
    r"(?P<label>brier(?:\s+score)?|"
    r"log[\s-]?loss|logarithmic\s+loss|"
    r"expected\s+calibration\s+error|(?-i:ECE))"
    r"\s*(?:\([^)]*\)|with\s+\d+\s+(?:equal[\s-]?width\s+)?bins?)?"
    r"\s*(?:is|are|=|:|of)?\s*" + _APPROX
    + rf"(?P<value>{_NUM})\s*(?P<percent>%?)",
    re.IGNORECASE)
_PROBS_RE = re.compile(
    r"\b(?:predicted\s+|forecast\s+)?probabilities\s*"
    r"(?:are|is|=|:)?\s*\[([^\]]*)\]",
    re.IGNORECASE)
_LABELS_RE = re.compile(
    r"\b(?:actual\s+)?(?:labels?|outcomes?)\s*"
    r"(?:are|is|=|:)?\s*\[([^\]]*)\]",
    re.IGNORECASE)
_BINS_RE = re.compile(
    r"\b(\d+)\s+(?:equal[\s-]?width\s+)?bins?\b",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _trap_text(claimed, tolerance, expected, traps):
    best = None
    for value, description in traps:
        if value is not None and math.isfinite(value) \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _verdict(kind, label, raw, percent, claim, approx,
             expected, workings, traps):
    claimed = _num(raw) / (100.0 if percent else 1.0)
    if not math.isfinite(expected):
        return [_issue(
            kind, claim,
            f"{label} is infinite, not {_fmt(claimed)} "
            f"({workings})")]
    tolerance = _tolerance(raw, 0.01 if percent else 1.0,
                           expected, approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance, expected, traps)
    return [_issue(kind, claim, detail)]


def _list(pattern, sentence):
    match = pattern.search(sentence)
    if match is None:
        return None
    return [_num(raw) for raw in
            re.findall(_NUM, match.group(1))]


def _metrics(sentence):
    """(values, workings) or (None, invalid) or (None, None)."""
    probs = _list(_PROBS_RE, sentence)
    labels = _list(_LABELS_RE, sentence)
    if probs is None or labels is None:
        return None, None
    if not probs or not labels:
        return None, (
            "calibration metrics are undefined for an "
            "empty probability/label list: there is "
            "nothing to average, so they are not 0")
    if len(probs) != len(labels):
        return None, (
            f"{len(probs)} probabilities but "
            f"{len(labels)} labels: calibration needs "
            "one label per predicted probability")
    bad_p = [p for p in probs if not 0.0 <= p <= 1.0]
    if bad_p:
        return None, (
            f"predicted probability {_fmt(bad_p[0])} "
            "lies outside [0, 1]")
    bad_y = [y for y in labels if y not in (0.0, 1.0)]
    if bad_y:
        return None, (
            f"label {_fmt(bad_y[0])} is not 0 or 1: "
            "this audit covers binary outcomes")
    bins_match = _BINS_RE.search(sentence)
    bins = int(bins_match.group(1)) if bins_match else 10
    if bins < 1 or bins > 100:
        return None, (
            f"ECE with {bins} bins is not a usable "
            "binning (1-100 equal-width bins)")
    n = len(probs)
    sse = sum((p - y) ** 2 for p, y in zip(probs, labels))
    brier = sse / n
    if any((p == 0.0 and y == 1.0) or (p == 1.0 and y == 0.0)
           for p, y in zip(probs, labels)):
        log_loss = math.inf
    else:
        log_loss = -sum(
            y * math.log(p) if y else math.log(1 - p)
            for p, y in zip(probs, labels)
            if 0.0 < p < 1.0) / n
    grouped: dict[int, list[tuple[float, float]]] = {}
    for p, y in zip(probs, labels):
        grouped.setdefault(min(int(p * bins), bins - 1),
                           []).append((p, y))
    gaps = []
    ece = 0.0
    for members in grouped.values():
        accuracy = sum(y for _, y in members) / len(members)
        confidence = sum(p for p, _ in members) / len(members)
        gap = abs(accuracy - confidence)
        gaps.append(gap)
        ece += len(members) / n * gap
    values = {
        "brier": brier,
        "sse": sse,
        "log_loss": log_loss,
        "log_loss_bits": (log_loss / math.log(2)
                          if math.isfinite(log_loss)
                          else math.inf),
        "ece": ece,
        "mce": max(gaps),
        "unweighted_ece": sum(gaps) / len(gaps),
        "mae": sum(abs(p - y)
                   for p, y in zip(probs, labels)) / n,
        "rmse": math.sqrt(brier),
        "error_rate": sum(
            1 for p, y in zip(probs, labels)
            if (p >= 0.5) != bool(y)) / n,
        "bins": bins,
    }
    workings = (
        f"probabilities {probs}, labels "
        f"{[int(y) for y in labels]}")
    return values, workings


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    matches = list(_CLAIM_RE.finditer(sentence))
    if not matches:
        return []
    values, workings = _metrics(sentence)
    if values is None and workings is None:
        return []
    results = []
    for match in matches:
        label = " ".join(
            match.group("label").lower().split())
        raw = match.group("value")
        percent = match.group("percent") == "%"
        claimed = _num(raw) / (100.0 if percent else 1.0)
        if label.startswith("brier"):
            kind, name, key = (
                "wrong_brier_score", "Brier score", "brier")
        elif "calibration" in label or label == "ece":
            kind, name, key = (
                "wrong_ece",
                "expected calibration error (ECE)", "ece")
        else:
            kind, name, key = (
                "wrong_log_loss", "log loss", "log_loss")
        if key in ("brier", "ece") \
                and not 0.0 <= claimed <= 1.0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"{name} cannot be {_fmt(claimed)}: it "
                "lies in [0, 1]"))
            continue
        if key == "log_loss" and claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"log loss cannot be {_fmt(claimed)}: "
                "it is a mean negative log-likelihood, "
                "so it is never below 0"))
            continue
        if values is None:
            results.append(_issue(
                "invalid_configuration", claim, workings))
            continue
        if key == "brier":
            traps = [
                (values["sse"],
                 "the sum of squared errors, not the "
                 "Brier score -- Brier is the mean, so "
                 "divide by the number of predictions"),
                (values["mae"],
                 "the mean absolute error, not the "
                 "Brier score -- Brier squares each "
                 "error before averaging"),
                (values["rmse"],
                 "the RMSE (square root of the Brier "
                 "score), not the Brier score itself"),
                (values["log_loss"],
                 "the log loss, not the Brier score -- "
                 "log loss punishes confident errors "
                 "far harder"),
                (values["ece"],
                 "the ECE, not the Brier score -- ECE "
                 "measures the confidence/accuracy gap "
                 "per bin")]
            detail_workings = (
                "Brier = mean((p - y)^2); " + workings)
        elif key == "log_loss":
            traps = [
                (values["log_loss_bits"],
                 "the log loss in bits (base-2 log), "
                 "not nats -- divide by ln 2 to convert "
                 "bits to nats"),
                (values["brier"],
                 "the Brier score, not log loss -- "
                 "Brier is squared error, log loss is "
                 "negative log-likelihood"),
                (values["ece"],
                 "the ECE, not log loss"),
                (values["mae"],
                 "the mean absolute error, not log "
                 "loss")]
            detail_workings = (
                "log loss = -mean(y ln p + "
                "(1-y) ln(1-p)) in nats; " + workings)
        else:
            traps = [
                (values["mae"],
                 "the mean absolute error, not ECE -- "
                 "ECE first groups predictions into "
                 "confidence bins, then compares each "
                 "bin's accuracy with its mean "
                 "confidence"),
                (values["mce"],
                 "the maximum calibration error (the "
                 "worst bin's gap), not ECE -- ECE "
                 "weights every bin by its share"),
                (values["unweighted_ece"],
                 "the unweighted average of bin gaps, "
                 "not ECE -- bins count in proportion "
                 "to how many predictions fall in them"),
                (values["brier"],
                 "the Brier score, not ECE"),
                (values["error_rate"],
                 "the 0.5-threshold error rate, not "
                 "ECE -- calibration is about the "
                 "probabilities, not the hard labels")]
            detail_workings = (
                f"ECE over {values['bins']} equal-width "
                "bins = sum of bin share x |accuracy - "
                "mean confidence|; " + workings)
        results.extend(_verdict(
            kind, name, raw, percent, claim, approx,
            values[key], detail_workings, traps))
    return results


def extract_calibration(content: str) -> list[dict]:
    """Stated Brier / log-loss / ECE claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step calibration issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_calibration(step.content)
        results.append({
            "step": step,
            "calibration_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def calibration(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong calibration maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in CALIBRATION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "calibration_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["calibration_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["calibration_claims_checked"] += checked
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
                "calibration_claims_checked": checked,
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
        checked = agent["calibration_claims_checked"]
        by_agent.append({
            **agent, "calibration_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["calibration_error_rate"] is None,
        -(a["calibration_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_calibration_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_calibration_claims": steps_with_claims,
        "calibration_claims_checked": claims_checked,
        "calibration_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "calibration_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Brier score, log loss and ECE claims "
            "in output steps are recomputed from the "
            "predicted-probability and label lists stated "
            "with them -- so probabilities [0.85, 0.82, "
            "0.15, 0.12, 0.18] against labels "
            "[1, 0, 0, 0, 0] give Brier score 0.153 "
            "(mean squared error; 0.764 is the "
            "un-divided sum), log loss 0.473 nats "
            "(0.683 is bits) and ECE 0.224 over 10 "
            "equal-width bins (0.284 is the MAE, 0.335 "
            "the worst bin). A confidently wrong "
            "probability of exactly 0 or 1 makes log "
            "loss infinite. Multi-class and quantile "
            "binning are not parsed. The judge checks "
            "that numbers appear in evidence, never "
            "averages squared errors, so wrong "
            "calibration maths passes judging whenever "
            "its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
