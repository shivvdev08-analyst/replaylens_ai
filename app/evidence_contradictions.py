"""Evidence contradictions: do the retrieved chunks agree with each other?

The judge checks an answer against the *union* of its evidence chunks,
so if retrieval returns two chunks that contradict each other -- one
says refunds are allowed within 30 days, another says 14 days, or one
says customers can and the other says they cannot -- an answer quoting
either side looks grounded and passes. The failure is upstream of the
model: stale and current policy pages both in the index, two sources
that were never reconciled. No groundedness score can see it, because
the answer really is supported -- by one of two conflicting sources.

This audit compares evidence sentences *across* chunks of the same
output step (within one chunk, a rule and its exception are one source
talking; across chunks they are two sources disagreeing). A sentence
pair is only compared when it is clearly about the same statement:
content-token containment at or above ``min_overlap`` with at least
three shared tokens. Two conflict kinds are reported:

- ``negation_conflict`` -- same statement, opposite polarity (the
  judge's cue-word negation check, applied chunk against chunk).
- ``quantity_conflict`` -- same statement, quantities of one dimension
  (time/length/mass, unit-converted like the judge) with no value in
  common: "30 days" vs "14 days" conflicts, "720 hours" vs "30 days"
  does not, and a chunk mentioning an extra quantity the other simply
  omits does not either (the value sets still intersect).

Honest scope: a review queue, not a verdict. A general rule in one
chunk and a scoped exception in another ("refunds allowed within 30
days" / "refunds not allowed for digital goods within 30 days") can
look like a contradiction lexically, and paraphrased conflicts with
little shared vocabulary are invisible. Bare numbers without units and
prices are not compared. Rates are null when no output step carried
two or more chunks -- nothing was checkable, which is not "clean".
"""
from __future__ import annotations

import math
from collections import defaultdict

from .judge import _quantities, _tokens, has_negation, split_claims
from .models import StepType

_PREVIEW_CHARS = 160
_MAX_EXAMPLES_PER_STEP = 5
CONFLICT_KINDS = ("negation_conflict", "quantity_conflict")


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _PREVIEW_CHARS:
        return text[:_PREVIEW_CHARS].rstrip() + "…"
    return text


def _quantity_conflicts(sentence_a: str, sentence_b: str) -> list[str]:
    """Dimensions whose converted values share nothing between sentences."""
    def by_dimension(sentence: str) -> dict[str, list[tuple[float, str]]]:
        grouped: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for dimension, value, label in _quantities(sentence):
            grouped[dimension].append((value, label))
        return grouped

    conflicts = []
    quantities_a = by_dimension(sentence_a)
    quantities_b = by_dimension(sentence_b)
    for dimension in sorted(quantities_a.keys() & quantities_b.keys()):
        values_a = quantities_a[dimension]
        values_b = quantities_b[dimension]
        if any(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
               for a, _ in values_a for b, _ in values_b):
            continue  # a shared value: omission, not contradiction
        labels_a = ", ".join(sorted({label for _, label in values_a}))
        labels_b = ", ".join(sorted({label for _, label in values_b}))
        conflicts.append(f"{dimension}: {labels_a} vs {labels_b}")
    return conflicts


def _step_contradictions(step, min_overlap: float) -> list[dict]:
    """Conflicting sentence pairs across different chunks of one step."""
    chunk_sentences = [
        [(sentence, _tokens(sentence))
         for sentence in split_claims(chunk)]
        for chunk in step.evidence_chunks
    ]
    found: list[dict] = []
    seen: set[tuple] = set()
    for index_a in range(len(chunk_sentences)):
        for index_b in range(index_a + 1, len(chunk_sentences)):
            for sentence_a, tokens_a in chunk_sentences[index_a]:
                if not tokens_a:
                    continue
                for sentence_b, tokens_b in chunk_sentences[index_b]:
                    if not tokens_b:
                        continue
                    shared = len(tokens_a & tokens_b)
                    overlap = shared / min(len(tokens_a), len(tokens_b))
                    if shared < 3 or overlap < min_overlap:
                        continue
                    kinds = []
                    if has_negation(sentence_a) != has_negation(sentence_b):
                        kinds.append(("negation_conflict",
                                      "opposite negation polarity"))
                    for detail in _quantity_conflicts(sentence_a, sentence_b):
                        kinds.append(("quantity_conflict", detail))
                    for kind, detail in kinds:
                        key = (index_a, index_b, kind,
                               sentence_a.casefold(), sentence_b.casefold(),
                               detail)
                        if key in seen:
                            continue
                        seen.add(key)
                        found.append({
                            "kind": kind,
                            "detail": detail,
                            "chunk_a": index_a + 1,
                            "chunk_b": index_b + 1,
                            "sentence_a": _preview(sentence_a),
                            "sentence_b": _preview(sentence_b),
                            "overlap": round(overlap, 3),
                        })
    return found


def evidence_contradictions(traces, *, agent_name: str | None = None,
                            tag: str | None = None,
                            min_overlap: float = 0.5,
                            limit: int = 10) -> dict:
    """Audit multi-chunk output steps for cross-chunk contradictions."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    total_contradictions = 0
    by_kind = {kind: 0 for kind in CONFLICT_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0,
            "steps_with_contradictions": 0,
            "contradictions": 0,
        })
        for step in trace.steps:
            if step.type != StepType.output or len(step.evidence_chunks) < 2:
                continue
            steps_checked += 1
            agent["steps_checked"] += 1
            contradictions = _step_contradictions(step, min_overlap)
            if not contradictions:
                continue
            total_contradictions += len(contradictions)
            agent["steps_with_contradictions"] += 1
            agent["contradictions"] += len(contradictions)
            traces_affected.add(trace.id)
            for item in contradictions:
                by_kind[item["kind"]] += 1
            worst.append({
                "trace_id": trace.id,
                "step_id": step.id,
                "agent_name": trace.agent_name,
                "input_preview": _preview(trace.input),
                "evidence_chunks": len(step.evidence_chunks),
                "contradiction_count": len(contradictions),
                "kinds": sorted({c["kind"] for c in contradictions}),
                # A passed verdict here is the point: the answer quoted
                # one side of a conflict and the judge saw support.
                "judge_passed": (
                    step.judge_result.passed if step.judge_result else None),
                "examples": contradictions[:_MAX_EXAMPLES_PER_STEP],
            })

    steps_with = sum(a["steps_with_contradictions"]
                     for a in per_agent.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["steps_checked"]
        by_agent.append({
            **agent,
            "contradiction_rate": (
                round(agent["steps_with_contradictions"] / checked, 3)
                if checked else None),
        })
    # Worst first; agents with nothing checkable (null rate) sort last,
    # never as the cleanest.
    by_agent.sort(key=lambda a: (
        a["contradiction_rate"] is None,
        -(a["contradiction_rate"] or 0),
        -a["contradictions"],
        a["agent_name"],
    ))
    worst.sort(key=lambda w: (-w["contradiction_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_multi_chunk_steps"
    elif total_contradictions:
        verdict = "contradictions_found"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "min_overlap": min_overlap,
        "total_traces": len(traces),
        "traces_with_contradictions": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_contradictions": steps_with,
        "contradiction_rate": (
            round(steps_with / steps_checked, 3) if steps_checked else None),
        "total_contradictions": total_contradictions,
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Sentences are compared across evidence chunks of one "
            "output step, never within a chunk (a rule and its "
            "exception in one source are not a retrieval conflict). "
            "The judge checks answers against the union of chunks, so "
            "an answer quoting either side of a contradiction can "
            "pass -- this is a review queue for the knowledge base, "
            "not a verdict on the agent. Scoped exceptions can look "
            "like conflicts lexically; paraphrased conflicts with "
            "little shared vocabulary are missed. Rate is null when "
            "no output step carried two or more chunks."
        ),
    }
