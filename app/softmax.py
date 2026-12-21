"""Softmax audit: grounded numbers, wrong probabilities.

The judge checks whether an answer's numbers appear in the
evidence. It never exponentiates or normalises. So with
logits [1, 2, 3], "the softmax is [0.17, 0.33, 0.5]" passes
judging whenever those numbers are grounded -- even though
that is each logit divided by the sum of the logits; softmax
is exp(z) / sum(exp(z)) = [0.09, 0.2447, 0.6652]. Softmax
(and its temperature, log-softmax and sigmoid cousins) is
the probability layer of every classifier and LLM, and the
classic errors are normalising the logits themselves,
applying sigmoid to each logit independently (those do not
sum to 1), quoting exp(z) unnormalised, and applying
temperature backwards (multiplying instead of dividing:
higher temperature flattens, lower sharpens).

This audit extracts stated claims from output steps and
recomputes them from the logits stated in the same sentence:

- ``wrong_softmax`` -- softmax(z) with optional stated
  temperature (softmax(z / T)); when the claimed vector is
  z/sum(z), sigmoid(z), uniform, exp(z) unnormalised, the
  no-temperature result, or softmax(z * T), the detail
  says so.
- ``wrong_log_softmax`` -- log of the above; every entry is
  a log-probability, so never positive.
- ``wrong_sigmoid`` -- sigmoid(x) = 1 / (1 + exp(-x));
  sigmoid(0) is exactly 0.5.
- ``dimension_mismatch`` -- claimed vector length differs
  from the number of logits.
- ``invalid_temperature`` -- temperature zero or negative:
  softmax divides by it, so it must be positive.
- ``impossible_value`` -- a claimed probability outside
  [0, 1], or a positive log-probability.

Percent vectors ([9%, 24%, 67%]) are read. Rounding to the
decimal places stated is honoured per component; an
explicitly approximate claim ("about [0.09, 0.24, 0.67]")
gets a 5% tolerance. Correct claims are counted too, so
the error rate has a denominator: an agent that never
states a checkable claim has none checked, not a perfect
score (``softmax_error_rate`` is null then).

Honest scope: only explicit forms ("softmax of [..] is
[..]", "log-softmax", "sigmoid(x) is ..", optional "with
temperature T") stating logits and the claimed result in
one sentence are recomputed. Masked/attention softmax
without stated logits, sparsemax/entmax variants, and
spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

SOFTMAX_KINDS = (
    "wrong_softmax", "wrong_log_softmax", "wrong_sigmoid",
    "dimension_mismatch", "invalid_temperature",
    "impossible_value")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)"
_VEC = r"\[[-+\d.,%\s]+\]"
_TEMP = (r"(?:with\s+temperature\s*(?:T\s*=\s*)?"
         rf"(?P<temp>{_NUM}))?")

_SOFTMAX_RE = re.compile(
    r"(?P<log>log[-\s])?softmax\b\s*" + _TEMP +
    r"\s*(?:of\s*)?\(?\s*"
    rf"(?P<logits>{_VEC})\s*\)?\s*"
    r"(?:at\s+temperature\s*(?:T\s*=\s*)?"
    rf"(?P<temp2>{_NUM}))?\s*"
    r"(?:=|is|equals?|gives?|:)?\s*"
    rf"(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_VEC})",
    re.IGNORECASE)

_SIGMOID_RE = re.compile(
    r"\bsigmoid\s*(?:of\s*)?\(?\s*"
    rf"(?P<x>{_NUM})\s*\)?\s*"
    r"(?:=|is|equals?|:)?\s*"
    rf"(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})\s*(?P<pct>%)?",
    re.IGNORECASE)


def _parse_vec(text: str):
    """[(raw, value_in_probability_units, was_percent)]."""
    parts = [p for p in re.split(r"[,\s]+", text.strip("[] "))
             if p]
    parsed = []
    for part in parts:
        pct = part.endswith("%")
        raw = part[:-1] if pct else part
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            return None
        parsed.append((raw, value / 100 if pct else value,
                       pct))
    return parsed or None


def _fmt_vec(values) -> str:
    return "[" + ", ".join(_fmt(v) for v in values) + "]"


def _softmax(logits, temperature=1.0):
    scaled = [z / temperature for z in logits]
    peak = max(scaled)  # shift for stability; result same
    exps = [math.exp(v - peak) for v in scaled]
    total = sum(exps)
    return [v / total for v in exps]


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


def _vec_matches(claimed, expected, approx) -> bool:
    return all(
        _matches(raw, value * 100 if pct else value,
                 want * 100 if pct else want, approx)
        for (raw, value, pct), want in zip(claimed, expected))


def _trap(claimed_values, logits, temperature):
    """Name the classic mistake the claimed vector matches."""
    def close(vector):
        return len(vector) == len(claimed_values) and all(
            abs(a - b) <= 0.01
            for a, b in zip(claimed_values, vector))

    candidates = []
    total = sum(logits)
    if total > 0 and all(z >= 0 for z in logits):
        candidates.append((
            [z / total for z in logits],
            "each logit divided by the sum of the logits, "
            "not softmax (softmax exponentiates first)"))
    candidates.append((
        [_sigmoid(z) for z in logits],
        "sigmoid applied to each logit independently, "
        "which does not sum to 1"))
    candidates.append((
        [1 / len(logits)] * len(logits),
        "the uniform distribution, as if the logits "
        "were all equal"))
    peak = max(logits)
    if peak <= 50:
        candidates.append((
            [math.exp(z) for z in logits],
            "exp(z) unnormalised, before dividing by "
            "the sum"))
    if temperature != 1.0:
        candidates.append((
            _softmax(logits),
            "the result with no temperature applied"))
        candidates.append((
            _softmax([z * temperature for z in logits]),
            "temperature applied backwards (logits "
            "multiplied by T instead of divided; higher "
            "temperature flattens, lower sharpens)"))
    for vector, description in candidates:
        if close(vector):
            return description
    return None


def _softmax_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    results: list[dict] = []
    for match in _SOFTMAX_RE.finditer(sentence):
        is_log = bool(match.group("log"))
        label = "Log-softmax" if is_log else "Softmax"
        kind = ("wrong_log_softmax" if is_log
                else "wrong_softmax")
        approx = bool(match.group("approx"))
        logits_parsed = _parse_vec(match.group("logits"))
        claimed = _parse_vec(match.group("claimed"))
        if logits_parsed is None or claimed is None:
            continue
        logits = [v for _, v, _ in logits_parsed]
        temp_raw = match.group("temp") or match.group("temp2")
        temperature = (float(temp_raw.replace(",", ""))
                       if temp_raw else 1.0)
        if temperature <= 0:
            results.append({
                "kind": "invalid_temperature", "claim": claim,
                "detail": f"{label} divides the logits by "
                          f"the temperature, so temperature "
                          f"{_fmt(temperature)} is invalid: "
                          f"temperature must be positive "
                          f"(higher flattens, lower "
                          f"sharpens)"})
            continue
        if len(claimed) != len(logits):
            results.append({
                "kind": "dimension_mismatch", "claim": claim,
                "detail": f"{label} of {_fmt_vec(logits)} "
                          f"has {len(logits)} entries, not "
                          f"{len(claimed)}: one probability "
                          f"per logit"})
            continue
        values = [v for _, v, _ in claimed]
        if is_log and any(v > 0 for v in values):
            results.append({
                "kind": "impossible_value", "claim": claim,
                "detail": f"Log-softmax entries are "
                          f"log-probabilities and never "
                          f"positive; {_fmt_vec(values)} "
                          f"is impossible"})
            continue
        if not is_log and any(v < 0 or v > 1 for v in values):
            results.append({
                "kind": "impossible_value", "claim": claim,
                "detail": f"Softmax entries are "
                          f"probabilities between 0 and 1 "
                          f"summing to 1; {_fmt_vec(values)} "
                          f"is impossible"})
            continue
        probs = _softmax(logits, temperature)
        expected = ([math.log(p) if p > 0 else float("-inf")
                     for p in probs] if is_log else probs)
        if _vec_matches(claimed, expected, approx):
            results.append({"kind": None, "claim": claim})
            continue
        temp_note = (f" at temperature {_fmt(temperature)}"
                     if temperature != 1.0 else "")
        detail = (
            f"{label} of {_fmt_vec(logits)}{temp_note} is "
            f"{_fmt_vec(expected)}, not "
            f"{_fmt_vec(values)}")
        if not is_log:
            trap = _trap(values, logits, temperature)
            if trap:
                detail += f" -- the claimed vector is {trap}"
            elif abs(sum(values) - 1) > 0.02:
                detail += (
                    f" -- the claimed entries sum to "
                    f"{_fmt(sum(values))}, and softmax "
                    f"probabilities always sum to 1")
        results.append({"kind": kind, "claim": claim,
                        "detail": detail})
    return results


def _sigmoid_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    results: list[dict] = []
    for match in _SIGMOID_RE.finditer(sentence):
        x = float(match.group("x").replace(",", ""))
        raw = match.group("claimed")
        claimed = float(raw.replace(",", ""))
        pct = bool(match.group("pct"))
        approx = bool(match.group("approx"))
        value = claimed / 100 if pct else claimed
        if value < 0 or value > 1:
            results.append({
                "kind": "impossible_value", "claim": claim,
                "detail": f"Sigmoid output is a probability "
                          f"between 0 and 1; {_fmt(value)} "
                          f"is impossible"})
            continue
        expected = _sigmoid(x)
        if _matches(raw, claimed,
                    expected * 100 if pct else expected,
                    approx):
            results.append({"kind": None, "claim": claim})
            continue
        detail = (f"Sigmoid({_fmt(x)}) is "
                  f"{_fmt(expected)}, not {_fmt(value)}")
        if x == 0:
            detail += " -- sigmoid(0) is exactly 0.5"
        results.append({"kind": "wrong_sigmoid",
                        "claim": claim, "detail": detail})
    return results


def extract_softmax(content: str) -> list[dict]:
    """Stated softmax/sigmoid claims in one output, checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_softmax_claims(sentence))
        results.extend(_sigmoid_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step softmax issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_softmax(step.content)
        results.append({
            "step": step,
            "softmax_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def softmax(traces, *, agent_name: str | None = None,
            tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated softmax maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in SOFTMAX_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "softmax_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["softmax_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "softmax_claims_checked"]
                agent["softmax_claims_checked"] += result[
                    "softmax_claims_checked"]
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
                "softmax_claims_checked": result[
                    "softmax_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong softmax is
                # the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["softmax_claims_checked"]
        by_agent.append({**agent, "softmax_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["softmax_error_rate"] is None,
        -(a["softmax_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_softmax_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_softmax_claims": steps_with_claims,
        "softmax_claims_checked": claims_checked,
        "softmax_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "softmax_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated softmax, log-softmax and sigmoid claims "
            "in output steps are recomputed from the logits "
            "stated with them: softmax([1, 2, 3]) is about "
            "[0.09, 0.2447, 0.6652], not [0.17, 0.33, 0.5] "
            "(that is each logit divided by the sum of the "
            "logits; softmax exponentiates first). Sigmoid "
            "per logit does not sum to 1, temperature "
            "divides the logits (higher flattens), and "
            "sigmoid(0) is exactly 0.5. The judge checks "
            "that numbers appear in evidence, never "
            "exponentiates or normalises, so wrong softmax "
            "maths passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst step "
            "is exactly that case. Rounding to the stated "
            "decimal places is honoured. Correct claims "
            "are counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
