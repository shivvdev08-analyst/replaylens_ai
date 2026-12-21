"""Attention audit: grounded numbers, wrong attention maths.

The judge checks whether an answer's numbers appear in the
evidence. It never takes a dot product, divides by sqrt(d_k)
or softmaxes. So with query [2, 0] and keys [[1, 0], [0, 1]],
"the attention weights are [0.88, 0.12]" passes judging
whenever those numbers are grounded -- even though that is
softmax of the raw dot products [2, 0]; scaled dot-product
attention divides by sqrt(d_k) first: softmax([2/sqrt(2), 0])
is about [0.804, 0.196]. The scaling is the whole point of
the formula (without it, large d_k makes dot products large,
softmax saturates and gradients vanish), and the classic
errors are forgetting it, dividing by d_k instead of
sqrt(d_k), averaging the values uniformly, and returning the
best-matching value vector outright (hard argmax) instead of
the weighted sum.

This audit extracts stated claims from output steps and
recomputes them from the query, keys and (for the output)
values stated in the same sentence:

- ``wrong_attention_weights`` -- softmax(q.K / sqrt(d_k));
  when the claimed vector is the unscaled softmax, the
  divide-by-d_k softmax, uniform, or the raw scores divided
  by their sum, the detail says so.
- ``wrong_attention_scores`` -- the scaled scores
  q.K / sqrt(d_k) themselves; raw dot products quoted as
  scores are named.
- ``wrong_attention_output`` -- sum_i w_i * v_i with the
  correct weights; unscaled-weights output, the uniform
  average of the values, and the argmax value vector are
  named when claimed.
- ``dimension_mismatch`` -- query/key lengths differ, the
  claimed weights do not have one entry per key, values do
  not match keys, or the output length differs from the
  value dimension.
- ``impossible_value`` -- a claimed weight outside [0, 1].

Percent weights ([80%, 20%]) are read. Rounding to the
decimal places stated is honoured per component; an
explicitly approximate claim gets a 5% tolerance. Correct
claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``attention_error_rate`` is null then).

Honest scope: only explicit forms stating a query vector,
a key matrix (and a value matrix for output claims) and
the claimed weights/scores/output in one sentence are
recomputed. Multi-head concatenation, causal masks,
positional encodings, cross-attention without stated
vectors, and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

ATTENTION_KINDS = (
    "wrong_attention_weights", "wrong_attention_scores",
    "wrong_attention_output", "dimension_mismatch",
    "impossible_value")

_APPROX = r"(?:about|around|roughly|approximately)"
_VEC = r"\[[-+0-9.,%\s]+\]"
_MAT = r"\[\s*(?:\[[-+0-9.,%\s]+\]\s*,?\s*)+\]"

_QUERY_RE = re.compile(
    rf"\bquery\b\s*(?:vector\s*)?(?:q\s*)?=?\s*"
    rf"(?P<vec>{_VEC})", re.IGNORECASE)
_KEYS_RE = re.compile(
    rf"\bkeys?\b\s*(?:matrix\s*)?(?:k\s*)?=?\s*"
    rf"(?P<mat>{_MAT})", re.IGNORECASE)
_VALUES_RE = re.compile(
    rf"\bvalues?\b\s*(?:matrix\s*)?(?:v\s*)?=?\s*"
    rf"(?P<mat>{_MAT})", re.IGNORECASE)
_CLAIM_RE = re.compile(
    r"\battention\s+(?P<what>weights|scores|output)\b\s*"
    r"(?:are|is|=|equals?|gives?|:)?\s*"
    rf"(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_VEC})", re.IGNORECASE)
_INNER_RE = re.compile(r"\[([-+0-9.,%\s]+)\]")


def _parse_vec(text: str):
    """[(raw, value, was_percent)] or None."""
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


def _parse_mat(text: str):
    rows = []
    for inner in _INNER_RE.findall(text):
        parsed = _parse_vec("[" + inner + "]")
        if parsed is None:
            return None
        rows.append([v for _, v, _ in parsed])
    return rows or None


def _fmt_vec(values) -> str:
    return "[" + ", ".join(_fmt(v) for v in values) + "]"


def _softmax(scores):
    peak = max(scores)
    exps = [math.exp(v - peak) for v in scores]
    total = sum(exps)
    return [v / total for v in exps]


def _vec_matches(claimed, expected, approx) -> bool:
    return all(
        _matches(raw, value * 100 if pct else value,
                 want * 100 if pct else want, approx)
        for (raw, value, pct), want in zip(claimed, expected))


def _close(claimed_values, vector) -> bool:
    return len(vector) == len(claimed_values) and all(
        abs(a - b) <= 0.01
        for a, b in zip(claimed_values, vector))


def _weights_trap(values, raw, d_k):
    candidates = [
        (_softmax(raw),
         "softmax of the raw dot products with no scaling "
         "-- attention divides by sqrt(d_k) first, or large "
         "d_k saturates the softmax"),
        (_softmax([s / d_k for s in raw]),
         "the scores divided by d_k instead of sqrt(d_k)"),
        ([1 / len(raw)] * len(raw),
         "the uniform distribution, as if every key "
         "matched equally"),
    ]
    total = sum(raw)
    if total > 0 and all(s >= 0 for s in raw):
        candidates.append((
            [s / total for s in raw],
            "each raw score divided by the sum of the "
            "scores, not softmax (softmax exponentiates "
            "first)"))
    for vector, description in candidates:
        if _close(values, vector):
            return description
    return None


def _output_trap(values, raw, d_k, value_rows):
    def combine(weights):
        return [sum(w * row[j] for w, row in
                    zip(weights, value_rows))
                for j in range(len(value_rows[0]))]

    candidates = [
        (combine(_softmax(raw)),
         "the output from unscaled weights (no division "
         "by sqrt(d_k))"),
        (combine([1 / len(raw)] * len(raw)),
         "the plain average of the value vectors, as if "
         "every key matched equally"),
        (list(value_rows[max(range(len(raw)),
                              key=lambda i: raw[i])]),
         "the single best-matching value vector (hard "
         "argmax), not the weighted sum over all values"),
    ]
    for vector, description in candidates:
        if _close(values, vector):
            return description
    return None


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    query_match = _QUERY_RE.search(sentence)
    keys_match = _KEYS_RE.search(sentence)
    if not query_match or not keys_match:
        return []
    query_parsed = _parse_vec(query_match.group("vec"))
    keys = _parse_mat(keys_match.group("mat"))
    if query_parsed is None or keys is None:
        return []
    query = [v for _, v, _ in query_parsed]
    values_match = _VALUES_RE.search(sentence)
    value_rows = (_parse_mat(values_match.group("mat"))
                  if values_match else None)

    results: list[dict] = []
    for match in _CLAIM_RE.finditer(sentence):
        what = match.group("what").lower()
        approx = bool(match.group("approx"))
        claimed = _parse_vec(match.group("claimed"))
        if claimed is None:
            continue
        values = [v for _, v, _ in claimed]
        if any(len(k) != len(query) for k in keys):
            results.append({
                "kind": "dimension_mismatch", "claim": claim,
                "detail": f"Query {_fmt_vec(query)} has "
                          f"{len(query)} entries but a key "
                          f"has a different length: q.K "
                          f"needs one entry per dimension"})
            continue
        d_k = len(query)
        raw = [sum(q * k for q, k in zip(query, key))
               for key in keys]
        scaled = [s / math.sqrt(d_k) for s in raw]
        weights = _softmax(scaled)

        if what == "weights":
            if len(claimed) != len(keys):
                results.append({
                    "kind": "dimension_mismatch",
                    "claim": claim,
                    "detail": f"Attention weights over "
                              f"{len(keys)} keys have "
                              f"{len(keys)} entries, not "
                              f"{len(claimed)}: one weight "
                              f"per key"})
                continue
            if any(v < 0 or v > 1 for v in values):
                results.append({
                    "kind": "impossible_value",
                    "claim": claim,
                    "detail": f"Attention weights are "
                              f"probabilities between 0 "
                              f"and 1 summing to 1; "
                              f"{_fmt_vec(values)} is "
                              f"impossible"})
                continue
            if _vec_matches(claimed, weights, approx):
                results.append({"kind": None,
                                "claim": claim})
                continue
            detail = (
                f"Attention weights for query "
                f"{_fmt_vec(query)} over {len(keys)} keys "
                f"are {_fmt_vec(weights)}, not "
                f"{_fmt_vec(values)} (scores "
                f"{_fmt_vec(raw)} divided by sqrt({d_k}))")
            trap = _weights_trap(values, raw, d_k)
            if trap:
                detail += f" -- the claimed vector is {trap}"
            elif abs(sum(values) - 1) > 0.02:
                detail += (
                    f" -- the claimed entries sum to "
                    f"{_fmt(sum(values))}, and attention "
                    f"weights always sum to 1")
            results.append({
                "kind": "wrong_attention_weights",
                "claim": claim, "detail": detail})

        elif what == "scores":
            if len(claimed) != len(keys):
                results.append({
                    "kind": "dimension_mismatch",
                    "claim": claim,
                    "detail": f"Attention scores over "
                              f"{len(keys)} keys have "
                              f"{len(keys)} entries, not "
                              f"{len(claimed)}"})
                continue
            if _vec_matches(claimed, scaled, approx):
                results.append({"kind": None,
                                "claim": claim})
                continue
            detail = (
                f"Scaled attention scores for query "
                f"{_fmt_vec(query)} are "
                f"{_fmt_vec(scaled)}, not "
                f"{_fmt_vec(values)}")
            if _close(values, raw):
                detail += (
                    " -- those are the raw dot products "
                    "q.K before dividing by sqrt(d_k)")
            results.append({
                "kind": "wrong_attention_scores",
                "claim": claim, "detail": detail})

        else:  # output
            if value_rows is None:
                continue
            if len(value_rows) != len(keys):
                results.append({
                    "kind": "dimension_mismatch",
                    "claim": claim,
                    "detail": f"{len(keys)} keys but "
                              f"{len(value_rows)} value "
                              f"vectors: one value per key"})
                continue
            if any(len(r) != len(value_rows[0])
                   for r in value_rows):
                continue
            if len(claimed) != len(value_rows[0]):
                results.append({
                    "kind": "dimension_mismatch",
                    "claim": claim,
                    "detail": f"Attention output has the "
                              f"value dimension "
                              f"{len(value_rows[0])}, not "
                              f"{len(claimed)}"})
                continue
            expected = [
                sum(w * row[j] for w, row in
                    zip(weights, value_rows))
                for j in range(len(value_rows[0]))]
            if _vec_matches(claimed, expected, approx):
                results.append({"kind": None,
                                "claim": claim})
                continue
            detail = (
                f"Attention output is "
                f"{_fmt_vec(expected)}, not "
                f"{_fmt_vec(values)} (weights "
                f"{_fmt_vec(weights)} times the values)")
            trap = _output_trap(values, raw, d_k,
                                value_rows)
            if trap:
                detail += f" -- the claimed vector is {trap}"
            results.append({
                "kind": "wrong_attention_output",
                "claim": claim, "detail": detail})
    return results


def extract_attention(content: str) -> list[dict]:
    """Stated attention claims in one output, checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step attention issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_attention(step.content)
        results.append({
            "step": step,
            "attention_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def attention(traces, *, agent_name: str | None = None,
              tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated attention maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in ATTENTION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "attention_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["attention_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "attention_claims_checked"]
                agent["attention_claims_checked"] += result[
                    "attention_claims_checked"]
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
                "attention_claims_checked": result[
                    "attention_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong attention maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["attention_claims_checked"]
        by_agent.append({**agent, "attention_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["attention_error_rate"] is None,
        -(a["attention_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_attention_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_attention_claims": steps_with_claims,
        "attention_claims_checked": claims_checked,
        "attention_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "attention_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated attention weights, scores and output "
            "in output steps are recomputed from the "
            "query, keys and values stated with them: "
            "weights = softmax(q.K / sqrt(d_k)), so query "
            "[2, 0] over keys [[1, 0], [0, 1]] gives "
            "about [0.804, 0.196], not [0.88, 0.12] (that "
            "is softmax of the raw dot products with no "
            "scaling). Dividing by d_k instead of "
            "sqrt(d_k), uniform weights, averaging the "
            "values and returning the best value vector "
            "are named when claimed. The judge checks "
            "that numbers appear in evidence, never takes "
            "a dot product, so wrong attention maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst "
            "step is exactly that case. Rounding to the "
            "stated decimal places is honoured. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
