"""PR AUC / average-precision audit: AP is not ROC AUC.

For imbalanced problems the precision-recall summary is the
honest one, and its classic reporting errors are quoting the
ROC AUC as average precision, quoting average precision as
the trapezoidal PR AUC (they are close but not equal), and
forgetting that the random baseline is the prevalence, not
0.5: "positive scores [0.9, 0.8, 0.4], negative scores
[0.7, 0.3, 0.2], so average precision is 0.889" passes
judging whenever 0.889 is grounded, even though 0.889 is
the ROC AUC (8 of 9 pairs); the positives sit at ranks
1, 2 and 4 with precisions 1, 1 and 3/4, so average
precision = (1 + 1 + 0.75) / 3 = 0.917, the trapezoidal
PR AUC is 0.903, and the prevalence baseline is 0.5.

This audit extracts stated claims from output steps and
recomputes them from the positive/negative score lists
stated in the same sentence (only sentences in an average
precision / PR AUC / prevalence context):

- ``wrong_average_precision`` -- AP = sum over distinct
  score thresholds of (recall gain) x (precision), the
  step-function definition; tied scores move together.
  ROC AUC, trapezoidal PR AUC, prevalence and final
  precision named as traps.
- ``wrong_pr_auc`` -- trapezoidal area under the
  (recall, precision) points at each distinct threshold,
  anchored at (0, 1). Average precision and ROC AUC named
  as traps. (Libraries differ on PR AUC interpolation;
  this convention is stated, not hidden.)
- ``wrong_baseline`` -- prevalence P / (P + N), the AP a
  random ranking scores; 0.5 named as the trap when the
  classes are not balanced.
- ``invalid_configuration`` -- a claimed value outside
  [0, 1], or an empty positive score list (no recall to
  gain, so AP is undefined -- not 0).

Correct claims are counted too, so the error rate has a
denominator (``pr_auc_error_rate`` is null when none was
stated). Honest scope: score lists stated in one sentence;
mean average precision over queries and stated PR points
are not parsed. "About" widens tolerance to 5%; otherwise
tolerance is half a unit of the last decimal shown.
Percentages are accepted.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

PR_AUC_KINDS = (
    "wrong_average_precision",
    "wrong_pr_auc",
    "wrong_baseline",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"average\s+precision|pr[\s-]?auc|auc[\s-]?pr|"
    r"precision[\s-]recall|prevalence|baseline|\bAP\b",
    re.IGNORECASE)
_CLAIM_RE = re.compile(
    r"(?P<label>(?<!mean\s)average\s+precision|"
    r"pr[\s-]?auc|auc[\s-]?pr|"
    r"precision[\s-]recall\s+(?:auc|area)|"
    r"area\s+under\s+the\s+precision[\s-]recall\s+curve|"
    r"(?:random\s+|pr\s+)?baseline|prevalence|"
    r"(?-i:AP))"
    r"\s*(?:is|are|=|:|of)?\s*" + _APPROX
    + rf"(?P<value>{_NUM})\s*(?P<percent>%?)",
    re.IGNORECASE)
_SCORES_RE = {
    "positive": re.compile(
        r"\bpositives?(?:\s+class)?\s+scores?\s*"
        r"(?:are|is|=|:)?\s*\[([^\]]*)\]",
        re.IGNORECASE),
    "negative": re.compile(
        r"\bnegatives?(?:\s+class)?\s+scores?\s*"
        r"(?:are|is|=|:)?\s*\[([^\]]*)\]",
        re.IGNORECASE),
}


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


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


def _scores(sentence, key):
    match = _SCORES_RE[key].search(sentence)
    if match is None:
        return None
    return [_num(raw) for raw in
            re.findall(_NUM, match.group(1))]


def _metrics(sentence):
    """(values, workings) or (None, invalid) or (None, None)."""
    positives = _scores(sentence, "positive")
    negatives = _scores(sentence, "negative")
    if positives is None or negatives is None:
        return None, None
    if not positives:
        return None, (
            "average precision is undefined with an empty "
            "positive score list: there is no recall to "
            "gain, so it is not 0")
    ranked = sorted(
        [(s, 1) for s in positives]
        + [(s, 0) for s in negatives],
        key=lambda item: -item[0])
    total_pos = len(positives)
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    points = [(0.0, 1.0)]
    precisions_at_positives = []
    index = 0
    while index < len(ranked):
        score = ranked[index][0]
        group_pos = group_neg = 0
        while index < len(ranked) \
                and ranked[index][0] == score:
            if ranked[index][1]:
                group_pos += 1
            else:
                group_neg += 1
            index += 1
        tp += group_pos
        fp += group_neg
        precision = tp / (tp + fp)
        recall = tp / total_pos
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        points.append((recall, precision))
        if group_pos:
            precisions_at_positives.append(
                f"{_fmt(precision)} at recall "
                f"{_fmt(recall)}")
    pr_auc = sum(
        (x2 - x1) * (y1 + y2) / 2
        for (x1, y1), (x2, y2) in zip(points, points[1:]))
    wins = sum(
        1.0 if p > n else 0.5 if p == n else 0.0
        for p in positives for n in negatives)
    roc_auc = (wins / (len(positives) * len(negatives))
               if negatives else None)
    values = {
        "average_precision": ap,
        "pr_auc": pr_auc,
        "prevalence": total_pos
        / (total_pos + len(negatives)),
        "roc_auc": roc_auc,
        "final_precision": total_pos
        / (total_pos + len(negatives)),
    }
    workings = (
        f"positives {positives}, negatives {negatives}; "
        "precision at each recall gain: "
        + ", ".join(precisions_at_positives))
    return values, workings


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    # Mean average precision averages over queries; the
    # single-list AP below is not MAP, so do not audit it.
    if re.search(r"mean\s+average\s+precision|\bMAP\b",
                 sentence, re.IGNORECASE) \
            and not re.search(
                r"(?<!mean\s)average\s+precision|pr[\s-]?auc",
                sentence, re.IGNORECASE):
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
        label = " ".join(match.group("label").lower().split())
        raw = match.group("value")
        percent = match.group("percent") == "%"
        claimed = _num(raw) / (100.0 if percent else 1.0)
        if label in ("average precision", "ap"):
            kind, name, key = (
                "wrong_average_precision",
                "average precision", "average_precision")
        elif label in ("baseline", "random baseline",
                       "pr baseline", "prevalence"):
            kind, name, key = (
                "wrong_baseline", "prevalence baseline",
                "prevalence")
        else:
            kind, name, key = (
                "wrong_pr_auc", "PR AUC", "pr_auc")
        if not 0.0 <= claimed <= 1.0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"{name} cannot be {_fmt(claimed)}: it "
                "lies in [0, 1]"))
            continue
        if values is None:
            results.append(_issue(
                "invalid_configuration", claim, workings))
            continue
        ap = values["average_precision"]
        pr = values["pr_auc"]
        prevalence = values["prevalence"]
        roc = values["roc_auc"]
        if key == "average_precision":
            traps = [
                (roc, "the ROC AUC, not average precision "
                      "-- ROC AUC ranks positive/negative "
                      "pairs, AP averages precision as "
                      "recall grows"),
                (pr, "the trapezoidal PR AUC, not average "
                     "precision -- AP is the step-function "
                     "sum, close to but not equal to the "
                     "trapezoidal area"),
                (prevalence,
                 "the prevalence baseline -- that is what "
                 "a random ranking scores, not this "
                 "ranking"),
                (values["final_precision"],
                 "the final precision once everything is "
                 "retrieved, not the average over recall "
                 "gains")]
            detail_workings = (
                "AP = sum of recall gain x precision; "
                + workings)
        elif key == "pr_auc":
            traps = [
                (ap, "average precision, not the "
                     "trapezoidal PR AUC -- AP is the "
                     "step-function sum, close to but not "
                     "equal to the trapezoidal area"),
                (roc, "the ROC AUC, not the PR AUC -- "
                      "different curves, and on imbalanced "
                      "data they tell different stories"),
                (prevalence,
                 "the prevalence baseline -- that is what "
                 "a random ranking scores, not this "
                 "ranking")]
            detail_workings = (
                "trapezoidal area under (recall, "
                "precision) points anchored at (0, 1); "
                + workings)
        else:
            traps = [
                (0.5, "0.5, the ROC AUC chance level -- "
                      "the PR baseline is the prevalence, "
                      "which is 0.5 only for balanced "
                      "classes"),
                (ap, "average precision itself, not the "
                     "baseline it should be compared "
                     "against")]
            detail_workings = (
                "prevalence = positives / (positives + "
                f"negatives); {workings}")
        results.extend(_verdict(
            kind, name, raw, percent, claim, approx,
            values[key], detail_workings, traps))
    return results


def extract_pr_auc(content: str) -> list[dict]:
    """Stated AP / PR AUC / baseline claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step PR AUC issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_pr_auc(step.content)
        results.append({
            "step": step,
            "pr_auc_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def pr_auc(traces, *,
           agent_name: str | None = None,
           tag: str | None = None,
           limit: int = 10) -> dict:
    """Audit output steps for wrong AP / PR AUC maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in PR_AUC_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "pr_auc_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["pr_auc_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["pr_auc_claims_checked"] += checked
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
                "pr_auc_claims_checked": checked,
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
        checked = agent["pr_auc_claims_checked"]
        by_agent.append({
            **agent, "pr_auc_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["pr_auc_error_rate"] is None,
        -(a["pr_auc_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_pr_auc_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_pr_auc_claims": steps_with_claims,
        "pr_auc_claims_checked": claims_checked,
        "pr_auc_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "pr_auc_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated average precision, PR AUC and "
            "prevalence-baseline claims in output steps "
            "are recomputed from the positive/negative "
            "score lists stated with them -- so positives "
            "[0.9, 0.8, 0.4] against negatives "
            "[0.7, 0.3, 0.2] sit at ranks 1, 2 and 4 "
            "with precisions 1, 1 and 0.75, giving "
            "average precision 0.917, trapezoidal PR AUC "
            "0.903 and prevalence baseline 0.5, while "
            "0.889 is the ROC AUC. AP is the "
            "step-function sum of recall gain x "
            "precision (tied scores move together); PR "
            "AUC here is the trapezoidal area anchored "
            "at (0, 1), a stated convention since "
            "libraries differ. Mean average precision "
            "over queries is not parsed. The judge checks "
            "that numbers appear in evidence, never ranks "
            "scores, so wrong AP maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
