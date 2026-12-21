"""Loss audit: grounded numbers, wrong loss maths.

The judge checks whether an answer's numbers appear in the
evidence. It never takes a logarithm. So "true label 1,
predicted probability 0.9, binary cross-entropy loss is 0.9"
passes judging whenever 0.9 is grounded -- even though the
loss is -ln(0.9) = 0.105, and 0.9 is just the probability
quoted back as its own loss. The same gap covers the
wrong-side probability (-ln(1-p) for a positive label, which
punishes a confident correct answer), bits quoted where
nats are meant (-log2 vs -ln, a 1.44x difference), negative
losses (impossible: -ln of a probability is never below 0),
and hinge loss quoted without the max(0, ...) floor, so a
well-classified point reports a negative loss.

This audit extracts stated claims from output steps and
recomputes them from the label/probability/score stated in
the same sentence:

- ``wrong_loss_value`` -- binary cross-entropy / log loss
  -(y ln p + (1-y) ln(1-p)) from stated y in {0, 1} and p;
  categorical cross-entropy -ln(p_true) from a stated
  true-class probability; hinge loss max(0, 1 - y*f) from
  stated y in {-1, 1} and score f. Probability quoted as
  loss, wrong-side probability, bits-for-nats and the
  unfloored hinge value are named. If the sentence says
  bits / log base 2, the expected value is the log2 form.
- ``impossible_value`` -- a negative loss, or a finite loss
  when the model gave probability 0 to the true class
  (the loss is infinite; that is why implementations clip).
- ``invalid_configuration`` -- a probability outside
  [0, 1], or a label that is not 0/1 (BCE) or -1/1 (hinge).

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score (``loss_error_rate``
is null then).

Honest scope: only explicit forms naming the loss, its
inputs and the claimed value in one sentence are recomputed.
Averaged losses over a dataset, focal loss, label smoothing,
MSE/MAE (the regression-metrics audit) and spelled-out
numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

LOSS_KINDS = (
    "wrong_loss_value",
    "impossible_value",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_BITS_RE = re.compile(
    r"\b(?:bits?|log\s*base\s*2|log2)\b", re.IGNORECASE)

# Inputs stated anywhere in the sentence.
_Y_RE = re.compile(
    rf"\b(?:true\s+label|label|y)\s*(?:is|=|:)?\s*({_NUM})",
    re.IGNORECASE)
_P_RE = re.compile(
    rf"\b(?:predicted\s+probability|probability|p)\s*"
    rf"(?:is|=|:)?\s*({_NUM})", re.IGNORECASE)
_P_TRUE_RE = re.compile(
    rf"\b(?:true[-\s]class\s+probability|"
    rf"probability\s+of\s+the\s+true\s+class)\s*"
    rf"(?:is|=|:)?\s*({_NUM})", re.IGNORECASE)
_SCORE_RE = re.compile(
    rf"\b(?:score|margin|f(?:\(x\))?)\s*(?:is|=|:)?\s*"
    rf"({_NUM})", re.IGNORECASE)

# Claimed value: "<loss name> (loss)? is X", also the
# functional form BCE(y=1, p=0.9) is X / hinge(y=1, f=0.5).
_BCE_CLAIM_RE = re.compile(
    r"\b(?:binary\s+cross[-\s]entropy|bce|log[-\s]loss)\b"
    r"(?:\s+loss)?\s*(?:\([^)]*\))?\s*"
    r"(?:is|=|:|equals?|gives?)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})", re.IGNORECASE)
_CE_CLAIM_RE = re.compile(
    r"\b(?:categorical\s+)?cross[-\s]entropy\b"
    r"(?:\s+loss)?\s*(?:\([^)]*\))?\s*"
    r"(?:is|=|:|equals?|gives?)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})", re.IGNORECASE)
_HINGE_CLAIM_RE = re.compile(
    r"\bhinge\b(?:\s+loss)?\s*(?:\([^)]*\))?\s*"
    r"(?:is|=|:|equals?|gives?)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _check_bce(y, p, claimed_raw, claim, approx, bits,
               categorical=False):
    label = ("Cross-entropy loss" if categorical
             else "Binary cross-entropy loss")
    if p is None or (y is None and not categorical):
        return []  # inputs not stated: not checkable
    if not 0.0 <= p <= 1.0:
        return [_issue(
            "invalid_configuration", claim,
            f"Probability {_fmt(p)} is outside [0, 1]: "
            f"a predicted probability cannot exceed 1 or "
            f"go below 0, so no log loss exists for it")]
    if not categorical and y not in (0.0, 1.0):
        return [_issue(
            "invalid_configuration", claim,
            f"Binary cross-entropy label {_fmt(y)} is not "
            f"0 or 1: BCE is defined for a binary label "
            f"(hinge loss is the one that uses -1/+1)")]
    claimed = float(claimed_raw)
    p_true = p if categorical or y == 1.0 else 1.0 - p
    if claimed < 0:
        return [_issue(
            "impossible_value", claim,
            f"{label} cannot be negative: it is "
            f"-ln(probability of the true class), and "
            f"that is never below 0 (0 only at p = 1)")]
    if p_true == 0.0:
        return [_issue(
            "impossible_value", claim,
            f"{label} is infinite here, not "
            f"{_fmt(claimed)}: the model gave probability "
            f"0 to the true class, and -ln(0) diverges "
            f"(that is why implementations clip p)")]
    log = math.log2 if bits else math.log
    expected = -log(p_true)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    unit = "bits (log base 2)" if bits else "nats (natural log)"
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} (-ln of the true-class "
              f"probability {_fmt(p_true)}, in {unit}: a "
              f"confident correct answer has loss near 0)")
    traps = [
        (p, "the predicted probability itself quoted as "
            "its own loss -- the loss is -ln(p) for a "
            "positive label, not p"),
        (1.0 - p, "1 - p, the error rate of the "
                  "probability, not -ln of it"),
    ]
    if not categorical and 0.0 < p < 1.0:
        wrong_side = -log(1.0 - p_true)
        traps.append((
            wrong_side,
            "the wrong-side probability: -ln(1 - p) "
            "instead of -ln(p) punishes a confident "
            "correct answer as if it were wrong"))
    if not bits and p_true > 0:
        traps.append((
            -math.log2(p_true),
            "the value in bits (-log2) quoted where nats "
            "(-ln) are meant -- they differ by a factor "
            "of 1/ln(2), about 1.44"))
    for value, description in traps:
        if _matches(claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            detail += f" -- the claimed value is {description}"
            break
    return [_issue("wrong_loss_value", claim, detail)]


def _check_hinge(y, score, claimed_raw, claim, approx):
    if y is None or score is None:
        return []
    if y not in (-1.0, 1.0):
        return [_issue(
            "invalid_configuration", claim,
            f"Hinge loss label {_fmt(y)} is not -1 or +1: "
            f"hinge loss uses signed labels "
            f"(binary cross-entropy is the 0/1 one)")]
    claimed = float(claimed_raw)
    margin = y * score
    expected = max(0.0, 1.0 - margin)
    if claimed < 0:
        return [_issue(
            "impossible_value", claim,
            f"Hinge loss cannot be negative: it is "
            f"max(0, 1 - y*f), floored at 0 once the "
            f"margin y*f reaches 1")]
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (f"Hinge loss is {_fmt(expected)}, not "
              f"{_fmt(claimed)} (max(0, 1 - y*f) with "
              f"y = {_fmt(y)} and score f = {_fmt(score)}, "
              f"so the margin y*f is {_fmt(margin)})")
    traps = [
        (1.0 - margin,
         "1 - y*f without the max(0, ...) floor -- past "
         "a margin of 1 the loss stops at 0, it does not "
         "keep rewarding confidence"),
        (margin, "the margin y*f itself, not the loss -- "
                 "a bigger margin means a smaller loss"),
        (max(0.0, 1.0 - score),
         "the value ignoring the label sign: 1 - f "
         "instead of 1 - y*f, which flips the loss for "
         "negative examples"),
    ]
    for value, description in traps:
        if _matches(claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            detail += f" -- the claimed value is {description}"
            break
    return [_issue("wrong_loss_value", claim, detail)]


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    bits = bool(_BITS_RE.search(sentence))
    y_match = _Y_RE.search(sentence)
    y = float(y_match.group(1)) if y_match else None
    results = []
    spans = []

    def fresh(match):
        return not any(match.start() < end
                       and match.end() > start
                       for start, end in spans)

    for match in _BCE_CLAIM_RE.finditer(sentence):
        spans.append((match.start(), match.end()))
        p_match = _P_RE.search(sentence)
        p = float(p_match.group(1)) if p_match else None
        results.extend(_check_bce(
            y, p, match.group(1), claim, approx, bits))
    for match in _HINGE_CLAIM_RE.finditer(sentence):
        if not fresh(match):
            continue
        spans.append((match.start(), match.end()))
        score_match = _SCORE_RE.search(sentence)
        score = (float(score_match.group(1))
                 if score_match else None)
        results.extend(_check_hinge(
            y, score, match.group(1), claim, approx))
    for match in _CE_CLAIM_RE.finditer(sentence):
        if not fresh(match):
            continue
        # Plain cross-entropy is only recomputed from a
        # stated true-class probability; distribution
        # cross-entropy is the entropy audit's job.
        p_match = _P_TRUE_RE.search(sentence)
        if not p_match:
            continue
        spans.append((match.start(), match.end()))
        results.extend(_check_bce(
            None, float(p_match.group(1)), match.group(1),
            claim, approx, bits, categorical=True))
    return results


def extract_loss(content: str) -> list[dict]:
    """Stated loss claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step loss issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_loss(step.content)
        results.append({
            "step": step,
            "loss_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def loss(traces, *, agent_name: str | None = None,
         tag: str | None = None,
         limit: int = 10) -> dict:
    """Audit output steps for wrong stated loss maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in LOSS_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "loss_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["loss_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["loss_claims_checked"]
                agent["loss_claims_checked"] += result[
                    "loss_claims_checked"]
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
                "loss_claims_checked": result[
                    "loss_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong loss maths is
                # the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["loss_claims_checked"]
        by_agent.append({**agent, "loss_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["loss_error_rate"] is None,
        -(a["loss_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_loss_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_loss_claims": steps_with_claims,
        "loss_claims_checked": claims_checked,
        "loss_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "loss_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated binary cross-entropy / log loss, "
            "categorical cross-entropy and hinge loss "
            "values in output steps are recomputed from "
            "the label and probability/score stated with "
            "them: for a positive label with p = 0.9 the "
            "loss is -ln(0.9) = 0.105, not 0.9 (the "
            "probability quoted as its own loss) and not "
            "-ln(0.1) (the wrong side); hinge loss is "
            "max(0, 1 - y*f), never negative. The judge "
            "checks that numbers appear in evidence, "
            "never takes a logarithm, so wrong loss maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst "
            "step is exactly that case. Correct claims "
            "are counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
