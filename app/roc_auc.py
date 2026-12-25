"""ROC AUC audit: the Gini coefficient is not the AUC.

ROC AUC is a ranking probability: the chance a random
positive scores above a random negative (ties count half).
Its classic reporting errors are quoting the Gini
coefficient 2*AUC - 1 as the AUC, quoting 1 - AUC after
flipping the labels, and treating a single operating point
as the whole curve: "positive scores [0.9, 0.8, 0.4],
negative scores [0.7, 0.3, 0.2], so the ROC AUC is 0.778"
passes judging whenever 0.778 is grounded, even though
0.778 is the Gini; 8 of the 9 positive/negative pairs rank
correctly, so AUC = 8/9 = 0.889. An AUC below 0.5 is real
(worse than chance -- flipping the scores gives 1 - AUC),
never impossible, while an AUC above 1 always is.

This audit extracts stated claims from output steps and
recomputes them from what is stated in the same sentence
(only sentences in an AUC / Gini context, so unrelated
numbers are not flagged):

- ``wrong_auc`` -- from stated positive/negative score
  lists by Mann-Whitney pair counting (ties 0.5), or from
  stated ROC points (FPR, TPR) by the trapezoidal rule,
  with (0, 0) and (1, 1) endpoints added if missing.
  Gini and flipped-label 1 - AUC named as traps.
- ``wrong_gini`` -- 2*AUC - 1, in [-1, 1]. The AUC itself
  and 2*AUC (the forgotten -1) named as traps.
- ``invalid_configuration`` -- a claimed AUC outside
  [0, 1] (or Gini outside [-1, 1]), an empty positive or
  negative score list (no pairs to rank), or ROC points
  outside the unit square or decreasing in FPR/TPR.

Correct claims are counted too, so the error rate has a
denominator (``roc_auc_error_rate`` is null when none was
stated). Honest scope: score lists or ROC points stated
in one sentence; partial AUC and multi-class AUC are not
parsed. "About" widens tolerance to 5%; otherwise
tolerance is half a unit of the last decimal shown.
Percentages are accepted.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

ROC_AUC_KINDS = (
    "wrong_auc",
    "wrong_gini",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(r"\b(?:auc|gini)\b", re.IGNORECASE)
_CLAIM_RE = re.compile(
    r"\b(roc[\s-]?auc|auc[\s-]?roc|auc|"
    r"gini(?:\s+coefficient)?)\b"
    r"\s*(?:is|are|=|:|of)?\s*" + _APPROX
    + rf"({_NUM})\s*(%?)",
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
_POINT_RE = re.compile(rf"\(\s*({_NUM})\s*,\s*({_NUM})\s*\)")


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


def _auc_from_sentence(sentence):
    """(auc, workings) or (None, invalid_detail) or
    (None, None) when nothing recomputable is stated."""
    positives = _scores(sentence, "positive")
    negatives = _scores(sentence, "negative")
    if positives is not None and negatives is not None:
        if not positives or not negatives:
            return None, (
                "AUC is undefined with an empty "
                f"{'positive' if not positives else 'negative'}"
                " score list: there are no "
                "positive/negative pairs to rank")
        wins = sum(
            1.0 if p > n else 0.5 if p == n else 0.0
            for p in positives for n in negatives)
        pairs = len(positives) * len(negatives)
        return wins / pairs, (
            f"{_fmt(wins)} of {pairs} positive/negative "
            "pairs rank correctly, ties counting half "
            f"(positives {positives}, "
            f"negatives {negatives})")
    if re.search(r"\broc\b[^.]*\bpoints?\b", sentence,
                 re.IGNORECASE):
        points = [(_num(x), _num(y)) for x, y in
                  _POINT_RE.findall(sentence)]
        if len(points) >= 2:
            for fpr, tpr in points:
                if not (0 <= fpr <= 1 and 0 <= tpr <= 1):
                    return None, (
                        f"ROC point ({_fmt(fpr)}, "
                        f"{_fmt(tpr)}) lies outside the "
                        "unit square: FPR and TPR are "
                        "rates in [0, 1]")
            for (x1, y1), (x2, y2) in zip(
                    points, points[1:]):
                if x2 < x1 or y2 < y1:
                    return None, (
                        "ROC points must not decrease in "
                        f"FPR or TPR as the threshold "
                        f"falls, but ({_fmt(x1)}, "
                        f"{_fmt(y1)}) is followed by "
                        f"({_fmt(x2)}, {_fmt(y2)})")
            curve = points
            if curve[0] != (0.0, 0.0):
                curve = [(0.0, 0.0)] + curve
            if curve[-1] != (1.0, 1.0):
                curve = curve + [(1.0, 1.0)]
            area = sum(
                (x2 - x1) * (y1 + y2) / 2
                for (x1, y1), (x2, y2)
                in zip(curve, curve[1:]))
            return area, (
                "trapezoidal area under the ROC points "
                + ", ".join(
                    f"({_fmt(x)}, {_fmt(y)})"
                    for x, y in curve))
    return None, None


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    matches = list(_CLAIM_RE.finditer(sentence))
    if not matches:
        return []
    auc, workings = _auc_from_sentence(sentence)
    if auc is None and workings is None:
        return []
    results = []
    for match in matches:
        label = " ".join(match.group(1).lower().split())
        raw, percent = match.group(2), match.group(3) == "%"
        claimed = _num(raw) / (100.0 if percent else 1.0)
        is_gini = label.startswith("gini")
        low, high = (-1.0, 1.0) if is_gini else (0.0, 1.0)
        if not low <= claimed <= high:
            results.append(_issue(
                "invalid_configuration", claim,
                f"{'Gini' if is_gini else 'ROC AUC'} "
                f"cannot be {_fmt(claimed)}: it lies in "
                f"[{_fmt(low)}, {_fmt(high)}]"
                + ("" if is_gini else
                   " -- below 0.5 is worse than chance "
                   "and real, above 1 never is")))
            continue
        if auc is None:
            results.append(_issue(
                "invalid_configuration", claim, workings))
            continue
        gini = 2 * auc - 1
        if is_gini:
            results.extend(_verdict(
                "wrong_gini", "Gini coefficient", raw,
                percent, claim, approx, gini,
                f"2*AUC - 1 with AUC {_fmt(auc)} "
                f"({workings})",
                [(auc, "the AUC itself -- Gini rescales "
                   "it to [-1, 1] via 2*AUC - 1, so "
                   "chance level is 0, not 0.5"),
                 (2 * auc, "2*AUC, before the -1 that "
                   "centres chance level at 0")]))
        else:
            results.extend(_verdict(
                "wrong_auc", "ROC AUC", raw, percent,
                claim, approx, auc, workings,
                [(gini, "the Gini coefficient "
                   "2*AUC - 1, not the AUC -- Gini "
                   "centres chance level at 0, AUC at "
                   "0.5"),
                 (1 - auc, "1 - AUC, the flipped-label "
                   "value -- swapping positive and "
                   "negative inverts the ranking")]))
    return results


def extract_roc_auc(content: str) -> list[dict]:
    """Stated AUC/Gini claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step ROC AUC issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_roc_auc(step.content)
        results.append({
            "step": step,
            "roc_auc_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def roc_auc(traces, *,
            agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong ROC AUC maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in ROC_AUC_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "roc_auc_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["roc_auc_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["roc_auc_claims_checked"] += checked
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
                "roc_auc_claims_checked": checked,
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
        checked = agent["roc_auc_claims_checked"]
        by_agent.append({
            **agent, "roc_auc_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["roc_auc_error_rate"] is None,
        -(a["roc_auc_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_roc_auc_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_roc_auc_claims": steps_with_claims,
        "roc_auc_claims_checked": claims_checked,
        "roc_auc_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "roc_auc_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated ROC AUC and Gini claims in output "
            "steps are recomputed from the positive/"
            "negative score lists stated with them "
            "(Mann-Whitney pair counting, ties half) or "
            "from stated ROC points (trapezoidal area, "
            "(0, 0)/(1, 1) endpoints added) -- so "
            "positives [0.9, 0.8, 0.4] against negatives "
            "[0.7, 0.3, 0.2] rank 8 of 9 pairs correctly "
            "for AUC 0.889, and quoting 0.778 is the "
            "Gini coefficient 2*AUC - 1, which centres "
            "chance at 0 instead of 0.5. Below 0.5 is "
            "worse than chance and real; above 1 is "
            "impossible. Partial and multi-class AUC "
            "are not parsed. The judge checks that "
            "numbers appear in evidence, never ranks "
            "pairs, so wrong AUC maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
