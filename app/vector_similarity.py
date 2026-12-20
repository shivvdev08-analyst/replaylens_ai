"""Vector-similarity audit: grounded numbers, wrong embedding maths.

The judge checks whether an answer's numbers appear in the
evidence. It never multiplies vector components. So with
a = [1, 0] and b = [1, 1], "the cosine similarity is 1.0"
passes judging whenever those numbers are grounded -- even
though cosine is dot/(|a||b|) = 1/sqrt(2) = 0.707, and 1.0
would mean the vectors point in exactly the same direction.
Cosine similarity is how embedding retrieval ranks chunks,
so quoting the dot product (1 here) as the cosine, or a
similarity above 1, is exactly the error that makes a RAG
answer's retrieval story wrong while sounding precise.

This audit extracts stated claims from output steps and
recomputes them from the bracketed vectors stated in the
same sentence:

- ``wrong_cosine_similarity`` -- dot/(|a||b|): direction
  only, scaling a vector does not change it.
- ``wrong_dot_product`` -- sum of component products:
  grows with magnitude, unlike cosine.
- ``wrong_magnitude`` -- sqrt(sum of squares), not the
  sum of components ([3, 4] has magnitude 5, not 7).
- ``wrong_euclidean_distance`` -- magnitude of a - b.
- ``undefined_similarity`` -- cosine with a zero vector:
  it has no direction, so similarity is undefined, not 0.
- ``dimension_mismatch`` -- vectors of different lengths
  cannot be dotted or compared component-wise.
- ``impossible_value`` -- cosine outside -1..1, or a
  negative magnitude/distance.

Cosine percent and decimal forms are both read. Rounding
to the decimal places stated is honoured; an explicitly
approximate claim ("about 0.71") gets a 5% tolerance.
Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``vector_error_rate`` is null then).

Honest scope: only explicit forms stating bracketed
vectors and the claimed value in one sentence are
recomputed; magnitude uses the first vector stated.
Manhattan distance, angle-in-degrees claims, sparse/
named-dimension embeddings and spelled-out numbers are
not parsed.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
VECTOR_KINDS = (
    "wrong_cosine_similarity", "wrong_dot_product",
    "wrong_magnitude", "wrong_euclidean_distance",
    "undefined_similarity", "dimension_mismatch",
    "impossible_value")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)"
_VECTOR_RE = re.compile(r"\[([-\d.,\s]+)\]")

_CLAIM_RES = (
    ("cosine", re.compile(
        r"\bcosine\s+similarity\b\s*"
        r"(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})\s*(?P<pct>%|percent)?",
        re.IGNORECASE)),
    ("dot", re.compile(
        r"\bdot\s+product\b\s*"
        r"(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})\s*(?P<pct>%|percent)?",
        re.IGNORECASE)),
    ("magnitude", re.compile(
        r"\b(?:magnitude|norm)\b"
        r"(?:\s+of\s+(?:vector\s+\w+\s*=\s*)?"
        r"(?:\[[^\]]+\]|\w+))?\s*"
        r"(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})\s*(?P<pct>%|percent)?",
        re.IGNORECASE)),
    ("distance", re.compile(
        r"\beuclidean\s+distance\b\s*"
        r"(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})\s*(?P<pct>%|percent)?",
        re.IGNORECASE)),
)

_LABEL = {"cosine": "Cosine similarity",
          "dot": "Dot product", "magnitude": "Magnitude",
          "distance": "Euclidean distance"}
_KIND = {"cosine": "wrong_cosine_similarity",
         "dot": "wrong_dot_product",
         "magnitude": "wrong_magnitude",
         "distance": "wrong_euclidean_distance"}


def _vectors(sentence: str) -> list[list[float]]:
    vectors = []
    for match in _VECTOR_RE.finditer(sentence):
        parts = [p for p in re.split(r"[,\s]+", match.group(1).strip())
                 if p]
        try:
            vectors.append([float(p) for p in parts])
        except ValueError:
            continue
    return [v for v in vectors if v]


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e18:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _fmt_vec(vector: list[float]) -> str:
    return "[" + ", ".join(_fmt(v) for v in vector) + "]"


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


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    vectors = _vectors(sentence)
    results: list[dict] = []
    for metric, pattern in _CLAIM_RES:
        for match in pattern.finditer(sentence):
            label = _LABEL[metric]
            raw = match.group("claimed")
            is_pct = bool(match.group("pct"))
            approx = bool(match.group("approx"))
            claimed = float(raw.replace(",", ""))
            if is_pct and metric != "cosine":
                continue  # a percent dot/magnitude is not checkable
            if is_pct:
                claimed /= 100

            if metric == "cosine" and abs(claimed) > 1:
                shown = (f"{_fmt(claimed * 100)}%" if is_pct
                         else _fmt(claimed))
                results.append({
                    "kind": "impossible_value", "claim": claim,
                    "detail": f"Cosine similarity lies between "
                              f"-1 and 1 (1 = same direction, "
                              f"0 = perpendicular, -1 = "
                              f"opposite); {shown} is "
                              f"impossible"})
                continue
            if metric in ("magnitude", "distance") and claimed < 0:
                results.append({
                    "kind": "impossible_value", "claim": claim,
                    "detail": f"{label} is a length, so it is "
                              f"never negative; "
                              f"{_fmt(claimed)} is impossible"})
                continue

            if metric == "magnitude":
                if not vectors:
                    continue
                vector = vectors[0]
                expected = _norm(vector)
                basis = f"sqrt of squared components of {_fmt_vec(vector)}"
            else:
                if len(vectors) < 2:
                    continue
                a, b = vectors[0], vectors[1]
                if len(a) != len(b):
                    results.append({
                        "kind": "dimension_mismatch",
                        "claim": claim,
                        "detail": f"{label} needs equal-length "
                                  f"vectors, but {_fmt_vec(a)} "
                                  f"has {len(a)} components and "
                                  f"{_fmt_vec(b)} has {len(b)}"})
                    continue
                dot = sum(x * y for x, y in zip(a, b))
                if metric == "dot":
                    expected = dot
                    basis = (f"component products of "
                             f"{_fmt_vec(a)} and {_fmt_vec(b)}")
                elif metric == "distance":
                    expected = _norm([x - y for x, y in zip(a, b)])
                    basis = (f"magnitude of {_fmt_vec(a)} - "
                             f"{_fmt_vec(b)}")
                else:  # cosine
                    if _norm(a) == 0 or _norm(b) == 0:
                        results.append({
                            "kind": "undefined_similarity",
                            "claim": claim,
                            "detail": f"Cosine similarity is "
                                      f"undefined for a zero "
                                      f"vector (it has no "
                                      f"direction), not "
                                      f"{_fmt(claimed)}"})
                        continue
                    expected = dot / (_norm(a) * _norm(b))
                    basis = (f"dot {_fmt(dot)} / "
                             f"(|a| {_fmt(_norm(a))} x "
                             f"|b| {_fmt(_norm(b))})")

            if _matches(raw, is_pct, claimed, expected, approx):
                results.append({"kind": None, "claim": claim})
            else:
                results.append({
                    "kind": _KIND[metric], "claim": claim,
                    "detail": f"{label} ({basis}) is "
                              f"{_fmt(expected)}, not "
                              f"{_fmt(claimed)}"})
    return results


def extract_vector_similarity(content: str) -> list[dict]:
    """Stated vector-similarity claims in one output, checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step vector-similarity issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_vector_similarity(step.content)
        results.append({
            "step": step,
            "vector_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def vector_similarity(traces, *, agent_name: str | None = None,
                      tag: str | None = None,
                      limit: int = 10) -> dict:
    """Audit output steps for wrong stated vector maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in VECTOR_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "vector_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["vector_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["vector_claims_checked"]
                agent["vector_claims_checked"] += result[
                    "vector_claims_checked"]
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
                "vector_claims_checked": result[
                    "vector_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong vector maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["vector_claims_checked"]
        by_agent.append({**agent, "vector_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["vector_error_rate"] is None,
        -(a["vector_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_vector_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_vector_claims": steps_with_claims,
        "vector_claims_checked": claims_checked,
        "vector_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "vector_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated cosine-similarity, dot-product, magnitude "
            "and Euclidean-distance claims in output steps are "
            "recomputed from the bracketed vectors stated with "
            "them: for a = [1, 0] and b = [1, 1] the dot "
            "product is 1 but cosine is 1/sqrt(2) = 0.707 -- "
            "cosine divides by both magnitudes, so scaling a "
            "vector never changes it, and it lies between -1 "
            "and 1. Magnitude is sqrt of squared components "
            "([3, 4] is 5, not 7); cosine with a zero vector "
            "is undefined, not 0. The judge checks that "
            "numbers appear in evidence, never multiplies "
            "components, so wrong vector maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Rounding to the stated decimal places is "
            "honoured. Correct claims are counted, so the "
            "rate is null -- not zero -- when none was stated. "
            "Manhattan distance and angle claims are not "
            "parsed."),
    }
