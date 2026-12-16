"""Duplicate evidence: the same chunk retrieved twice for one answer.

Evidence utilisation asks whether retrieved chunks were used. This asks
the deduplication question: within a single output step's evidence, how
many chunks repeat an earlier chunk? Both copies sat in the same context
window, so the repeat paid token/latency cost and may have crowded out a
distinct chunk top-k could have returned. The fix is usually chunking
overlap, a missing dedupe step, or the same document indexed twice.

Only duplicates *within one output step* count as redundant. The same
chunk retrieved for different questions (different traces/steps) is
normal reuse, not waste, and is never counted here.

A later chunk is redundant when it exactly matches an earlier chunk in
the same step after normalisation (case, whitespace and punctuation
folded), or when its distinct-token Jaccard similarity with an earlier
chunk is at least ``threshold`` (near-duplicate, e.g. overlapping
chunking windows). Near-duplicate matching requires at least five
distinct tokens on both sides, so short boilerplate fragments do not
collide by sharing a word or two. Each redundant chunk is counted once,
against the earliest chunk it duplicates, so three copies of one chunk
report two redundant chunks, not three pairs.

Honest scope: lexical matching, not semantic deduplication. A chunk
reworded with synonyms counts as distinct, and two chunks about the
same policy with genuinely different details can look near-identical at
a low threshold -- which is why the threshold defaults to 0.9 and the
examples show the actual text. Redundant characters are counted from
the stored chunk text; that is a context-size proxy, not a token count
or a dollar figure.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .models import StepType

_PREVIEW_CHARS = 120
_MIN_NEAR_TOKENS = 5
_WORD = re.compile(r"[a-z0-9]+")


def _normalise(chunk: str) -> str:
    return " ".join(_WORD.findall(chunk.lower()))


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _PREVIEW_CHARS:
        return text[:_PREVIEW_CHARS].rstrip() + "…"
    return text


def _step_duplicates(step, threshold: float) -> dict:
    """Redundant chunks in one output step, each counted once."""
    seen: list[dict] = []  # earlier non-redundant chunks
    redundant = []
    total_chars = 0
    empty = 0
    for index, chunk in enumerate(step.evidence_chunks):
        normalised = _normalise(chunk)
        if not normalised:
            empty += 1
            continue
        total_chars += len(chunk)
        tokens = set(normalised.split())
        match = None
        for earlier in seen:
            if normalised == earlier["normalised"]:
                match = {"kind": "exact", "similarity": 1.0,
                         "duplicates_index": earlier["index"]}
                break
            if (len(tokens) >= _MIN_NEAR_TOKENS
                    and len(earlier["tokens"]) >= _MIN_NEAR_TOKENS):
                union = tokens | earlier["tokens"]
                similarity = len(tokens & earlier["tokens"]) / len(union)
                if similarity >= threshold and (
                        match is None
                        or similarity > match["similarity"]):
                    match = {"kind": "near_duplicate",
                             "similarity": round(similarity, 3),
                             "duplicates_index": earlier["index"]}
        if match is None:
            seen.append({"index": index, "normalised": normalised,
                         "tokens": tokens})
        else:
            redundant.append({
                "index": index,
                "chars": len(chunk),
                "preview": _preview(chunk),
                "normalised": normalised,
                **match,
            })
    return {
        "chunks": len(step.evidence_chunks) - empty,
        "empty_chunks": empty,
        "total_chars": total_chars,
        "redundant": redundant,
        "redundant_chars": sum(r["chars"] for r in redundant),
    }


def _summarise(rows) -> dict:
    total_chunks = sum(r["stats"]["chunks"] for r in rows)
    redundant = sum(len(r["stats"]["redundant"]) for r in rows)
    total_chars = sum(r["stats"]["total_chars"] for r in rows)
    redundant_chars = sum(r["stats"]["redundant_chars"] for r in rows)
    return {
        "output_steps": len(rows),
        "steps_with_evidence": sum(
            1 for r in rows if r["stats"]["chunks"] > 0),
        "steps_with_duplicates": sum(
            1 for r in rows if r["stats"]["redundant"]),
        "total_chunks": total_chunks,
        "empty_chunks": sum(r["stats"]["empty_chunks"] for r in rows),
        "redundant_chunks": redundant,
        "exact_duplicates": sum(
            1 for r in rows for d in r["stats"]["redundant"]
            if d["kind"] == "exact"),
        "near_duplicates": sum(
            1 for r in rows for d in r["stats"]["redundant"]
            if d["kind"] == "near_duplicate"),
        # Null, not 0, when no evidence was retrieved: a duplicate rate
        # over zero chunks is undefined, and 0% would claim retrieval
        # was clean when there was no retrieval to check.
        "redundant_rate": (
            round(redundant / total_chunks, 3) if total_chunks else None),
        "total_evidence_chars": total_chars,
        "redundant_chars": redundant_chars,
        "redundant_char_rate": (
            round(redundant_chars / total_chars, 3)
            if total_chars else None),
    }


def evidence_duplicates(traces, agent_name: str | None = None,
                        tag: str | None = None, limit: int = 10,
                        threshold: float = 0.9) -> dict:
    """Within-step duplicate evidence over (optionally filtered) traces.

    ``agent_name`` is a case-insensitive substring, ``tag`` an exact tag
    match, ``threshold`` the near-duplicate Jaccard cutoff, and
    ``limit`` caps the worst-steps and most-duplicated-chunk lists.
    """
    selected = [
        t for t in traces
        if (agent_name is None
            or agent_name.lower() in t.agent_name.lower())
        and (tag is None or tag in t.tags)
    ]
    rows = [
        {"trace": t, "step": s, "stats": _step_duplicates(s, threshold)}
        for t in selected for s in t.steps if s.type == StepType.output
    ]

    by_agent = []
    for agent in sorted({r["trace"].agent_name for r in rows}):
        agent_rows = [r for r in rows if r["trace"].agent_name == agent]
        by_agent.append({"agent_name": agent, **_summarise(agent_rows)})
    # Worst redundancy first (the dedupe candidates); agents with no
    # retrieved evidence sort last, never as worst or best.
    by_agent.sort(key=lambda r: (
        r["redundant_rate"] is None,
        -(r["redundant_rate"] or 0),
        r["agent_name"],
    ))

    # Which exact chunks keep coming back duplicated, across steps.
    groups: dict[str, dict] = {}
    for row in rows:
        for dup in row["stats"]["redundant"]:
            if dup["kind"] != "exact":
                continue
            group = groups.setdefault(dup["normalised"], {
                "preview": dup["preview"],
                "redundant_occurrences": 0,
                "redundant_chars": 0,
                "trace_ids": set(),
                "agents": set(),
            })
            group["redundant_occurrences"] += 1
            group["redundant_chars"] += dup["chars"]
            group["trace_ids"].add(row["trace"].id)
            group["agents"].add(row["trace"].agent_name)
    most_duplicated = sorted(
        groups.values(),
        key=lambda g: (-g["redundant_occurrences"],
                       -g["redundant_chars"], g["preview"]),
    )[:limit]

    worst = sorted(
        (r for r in rows if r["stats"]["redundant"]),
        key=lambda r: (-len(r["stats"]["redundant"]),
                       -r["stats"]["redundant_chars"]),
    )[:limit]

    return {
        "total_traces": len(selected),
        "threshold": threshold,
        **_summarise(rows),
        "by_agent": by_agent,
        "most_duplicated_chunks": [
            {
                "preview": g["preview"],
                "redundant_occurrences": g["redundant_occurrences"],
                "redundant_chars": g["redundant_chars"],
                "traces": len(g["trace_ids"]),
                "agents": sorted(g["agents"]),
            }
            for g in most_duplicated
        ],
        "worst_steps": [
            {
                "trace_id": r["trace"].id,
                "agent_name": r["trace"].agent_name,
                "step_id": r["step"].id,
                "content_preview": _preview(r["step"].content),
                "chunks": r["stats"]["chunks"],
                "redundant_chunks": len(r["stats"]["redundant"]),
                "redundant_chars": r["stats"]["redundant_chars"],
                "duplicates": [
                    {k: d[k] for k in ("index", "duplicates_index",
                                       "kind", "similarity", "preview")}
                    for d in r["stats"]["redundant"]
                ],
            }
            for r in worst
        ],
        "note": (
            "Only duplicates within one answer's evidence count as "
            "redundant; the same chunk retrieved for different "
            "questions is normal reuse. Exact matches fold case, "
            "whitespace and punctuation; near-duplicates are lexical "
            f"token Jaccard >= {threshold}, not semantic dedupe, so "
            "reworded repeats count as distinct. Rates are null when "
            "no evidence was retrieved."
        ),
    }
