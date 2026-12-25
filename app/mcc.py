"""MCC audit: accuracy is not Matthews correlation.

On imbalanced data accuracy flatters a classifier, which is
why the Matthews correlation coefficient (MCC) and balanced
accuracy exist: MCC uses all four confusion cells and is 0
for chance-level prediction, +1 only for perfect prediction
and -1 for total disagreement. Its classic reporting error
is quoting accuracy (or F1, which ignores true negatives)
as MCC: "TP = 40, TN = 45, FP = 10, FN = 5, so the MCC is
0.85" passes judging whenever 0.85 is grounded, even though
0.85 is the accuracy; MCC = (40*45 - 10*5) /
sqrt(50*45*55*45) = 0.704. Balanced accuracy -- the mean of
recall and specificity -- is the companion check the
classification audit does not cover.

This audit extracts stated claims from output steps and
recomputes them from the TP/TN/FP/FN counts stated in the
same sentence (only sentences in an MCC / balanced-accuracy
context, so unrelated numbers are not flagged):

- ``wrong_mcc`` -- (TP*TN - FP*FN) /
  sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)), in [-1, 1].
  Accuracy, F1 and balanced accuracy named as traps.
- ``wrong_balanced_accuracy`` -- (recall + specificity) / 2.
  Accuracy, recall alone and specificity alone named.
- ``invalid_configuration`` -- a negative count, or a zero
  marginal (e.g. no predicted positives) where MCC is
  undefined: 0 is accepted by convention, 1 never is.

Correct claims are counted too, so the error rate has a
denominator (``mcc_error_rate`` is null when none was
stated). Honest scope: binary confusion counts stated in
one sentence; multi-class MCC is not parsed. "About"
widens tolerance to 5%; otherwise tolerance is half a unit
of the last decimal shown. Percentages are accepted.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

MCC_KINDS = (
    "wrong_mcc",
    "wrong_balanced_accuracy",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|\u2248)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:mcc|matthews|balanced\s+accuracy)\b",
    re.IGNORECASE)
_COUNT_LABELS = {
    "tp": r"(?:TP|true\s+positives?)",
    "tn": r"(?:TN|true\s+negatives?)",
    "fp": r"(?:FP|false\s+positives?)",
    "fn": r"(?:FN|false\s+negatives?)",
}
_CLAIM_RE = re.compile(
    r"\b(matthews\s+correlation(?:\s+coefficient)?|mcc|"
    r"balanced\s+accuracy)\b"
    r"\s*(?:is|are|=|:|of)?\s*" + _APPROX
    + rf"({_NUM})\s*(%?)",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _counts(sentence):
    found = {}
    for key, label in _COUNT_LABELS.items():
        match = re.search(
            rf"\b{label}\s*(?:=|is|equals?|of|:)\s*({_NUM})",
            sentence, re.IGNORECASE)
        if match is None:
            match = re.search(
                rf"\b({_NUM})\s+{label}\b",
                sentence, re.IGNORECASE)
        if match is not None:
            found[key] = _num(match.group(1))
    return found


def _trap_text(claimed, tolerance, expected, traps):
    best = None
    for value, description in traps:
        if value is not None \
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
    tolerance = _tolerance(raw, 0.01 if percent else 1.0,
                           expected, approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance, expected, traps)
    return [_issue(kind, claim, detail)]


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    matches = list(_CLAIM_RE.finditer(sentence))
    if not matches:
        return []
    counts = _counts(sentence)
    if len(counts) < 4:
        return []
    tp, tn = counts["tp"], counts["tn"]
    fp, fn = counts["fp"], counts["fn"]
    if min(counts.values()) < 0:
        return [_issue(
            "invalid_configuration", claim,
            "Confusion counts cannot be negative: "
            f"{_fmt(min(counts.values()))} is not a count, "
            "it is a sign error")]
    n = tp + tn + fp + fn
    accuracy = (tp + tn) / n if n else None
    f1 = (2 * tp / (2 * tp + fp + fn)
          if 2 * tp + fp + fn else None)
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    balanced = ((recall + specificity) / 2
                if recall is not None
                and specificity is not None else None)
    marginals = (tp + fp, tp + fn, tn + fp, tn + fn)
    mcc_value = None
    if all(m > 0 for m in marginals):
        mcc_value = ((tp * tn - fp * fn)
                     / math.sqrt(marginals[0] * marginals[1]
                                 * marginals[2]
                                 * marginals[3]))
    workings = (f"TP {_fmt(tp)}, TN {_fmt(tn)}, "
                f"FP {_fmt(fp)}, FN {_fmt(fn)}")
    results = []
    for match in matches:
        label = " ".join(match.group(1).lower().split())
        raw, percent = match.group(2), match.group(3) == "%"
        claimed = _num(raw) / (100.0 if percent else 1.0)
        if label == "balanced accuracy":
            if balanced is None:
                results.append(_issue(
                    "invalid_configuration", claim,
                    "Balanced accuracy is undefined here, "
                    f"not {_fmt(claimed)}: recall or "
                    "specificity has a zero denominator "
                    f"({workings}), so their mean does "
                    "not exist"))
                continue
            results.extend(_verdict(
                "wrong_balanced_accuracy",
                "Balanced accuracy", raw, percent, claim,
                approx, balanced,
                f"(recall {_fmt(recall)} + specificity "
                f"{_fmt(specificity)}) / 2 with {workings}",
                [(accuracy, "the plain accuracy -- "
                   "balanced accuracy averages recall and "
                   "specificity so the majority class "
                   "cannot dominate"),
                 (recall, "recall alone, before averaging "
                   "with specificity"),
                 (specificity, "specificity alone, before "
                   "averaging with recall"),
                 (mcc_value, "the MCC, not balanced "
                   "accuracy")]))
        else:
            if mcc_value is None:
                if claimed == 0:
                    results.append(
                        {"kind": None, "claim": claim})
                    continue
                results.append(_issue(
                    "invalid_configuration", claim,
                    f"MCC is undefined here, not "
                    f"{_fmt(claimed)}: a marginal is zero "
                    f"({workings}), so the denominator "
                    "sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)) "
                    "is zero -- 0 is the accepted "
                    "convention, never 1"))
                continue
            results.extend(_verdict(
                "wrong_mcc", "MCC", raw, percent, claim,
                approx, mcc_value,
                f"(TP*TN - FP*FN) / "
                "sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)) "
                f"with {workings}",
                [(accuracy, "the accuracy -- MCC uses all "
                   "four cells and is 0 at chance level, "
                   "so it stays honest on imbalanced "
                   "data where accuracy flatters"),
                 (f1, "the F1 score, which ignores true "
                   "negatives -- MCC counts them"),
                 (balanced, "the balanced accuracy, not "
                   "MCC")]))
    return results


def extract_mcc(content: str) -> list[dict]:
    """Stated MCC/balanced-accuracy claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step kappa issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_mcc(step.content)
        results.append({
            "step": step,
            "mcc_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def mcc(traces, *,
          agent_name: str | None = None,
          tag: str | None = None,
          limit: int = 10) -> dict:
    """Audit output steps for wrong MCC maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in MCC_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "mcc_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["mcc_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["mcc_claims_checked"] += checked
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
                "mcc_claims_checked": checked,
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
        checked = agent["mcc_claims_checked"]
        by_agent.append({
            **agent, "mcc_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["mcc_error_rate"] is None,
        -(a["mcc_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_mcc_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_mcc_claims": steps_with_claims,
        "mcc_claims_checked": claims_checked,
        "mcc_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "mcc_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated MCC (Matthews correlation coefficient) "
            "and balanced-accuracy claims in output steps "
            "are recomputed from the TP/TN/FP/FN counts "
            "stated with them: MCC = (TP*TN - FP*FN) / "
            "sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)) in [-1, 1] "
            "and balanced accuracy = (recall + "
            "specificity) / 2 -- so TP 40, TN 45, FP 10, "
            "FN 5 gives accuracy 0.85 and F1 0.842 but "
            "MCC 0.704; quoting 0.85 as MCC is accuracy, "
            "which flatters imbalanced data. A zero "
            "marginal makes MCC undefined (0 accepted by "
            "convention, never 1). Binary only; multi-class "
            "MCC is not parsed. The judge checks that "
            "numbers appear in evidence, never divides, "
            "so wrong MCC maths passes judging whenever "
            "its numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
