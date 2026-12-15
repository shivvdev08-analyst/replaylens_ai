"""Evidence utilisation: is retrieved evidence actually used in answers?

Groundedness asks whether the answer is supported by the evidence.
This asks the retrieval-side question: of the chunks retrieved and
attached to output steps, how many visibly contributed to the answer?
Persistently low utilisation means top-k is too large, the reranker is
weak, or chunks are off-topic -- all paying context-window cost for
nothing. Steps with no evidence at all are counted separately, since
an ungrounded answer is a different problem from unused evidence.

A chunk counts as "used" when at least two of its distinct content
tokens (the judge's vocabulary: lowercased, stopwords removed) appear
in the answer, or one when the chunk has fewer than two content
tokens. One shared word is too weak -- common domain terms ("refund")
appear in almost any chunk and answer. Chunk coverage (shared /
chunk content tokens) is reported as a mean so partial use is visible.

Honest scope: lexical overlap, not semantic use. A chunk the model
read and paraphrased with synonyms counts as unused, and a chunk
sharing vocabulary by coincidence counts as used. It is a tuning
signal for retrieval, not proof of what the model attended to.
"""
from __future__ import annotations

from .judge import _tokens
from .models import StepType
from .percentiles import distribution

_PREVIEW_CHARS = 120


def _chunk_used(shared: int, chunk_tokens: int) -> bool:
    if chunk_tokens == 0:
        return False
    return shared >= min(2, chunk_tokens)


def _step_stats(step) -> dict:
    answer_tokens = _tokens(step.content)
    chunks = []
    for chunk in step.evidence_chunks:
        chunk_tokens = _tokens(chunk)
        shared = len(chunk_tokens & answer_tokens)
        chunks.append({
            "used": _chunk_used(shared, len(chunk_tokens)),
            "coverage": (
                shared / len(chunk_tokens) if chunk_tokens else None),
        })
    used = sum(1 for c in chunks if c["used"])
    return {
        "chunks": len(chunks),
        "used": used,
        "unused": len(chunks) - used,
        "coverages": [c["coverage"] for c in chunks
                      if c["coverage"] is not None],
    }


def _summarise(pairs) -> dict:
    """Aggregate (trace, step, stats) triples into headline numbers."""
    total_chunks = sum(stats["chunks"] for _, _, stats in pairs)
    used_chunks = sum(stats["used"] for _, _, stats in pairs)
    coverages = [c for _, _, stats in pairs for c in stats["coverages"]]
    with_evidence = sum(1 for _, _, stats in pairs if stats["chunks"] > 0)
    return {
        "output_steps": len(pairs),
        "steps_with_evidence": with_evidence,
        "steps_without_evidence": len(pairs) - with_evidence,
        "total_chunks": total_chunks,
        "used_chunks": used_chunks,
        "unused_chunks": total_chunks - used_chunks,
        # Null, not 0 or 1, when nothing was retrieved: utilisation of
        # no evidence is undefined, and 0% would blame retrieval for
        # answers that never had evidence to use.
        "utilisation_rate": (
            round(used_chunks / total_chunks, 3) if total_chunks else None),
        "avg_chunks_per_output_step": (
            round(total_chunks / len(pairs), 2) if pairs else None),
        "avg_chunk_coverage": (
            round(sum(coverages) / len(coverages), 3) if coverages else None),
    }


def evidence_utilisation(traces, agent_name: str | None = None,
                         tag: str | None = None, limit: int = 10) -> dict:
    """Evidence use over output steps of (optionally filtered) traces.

    ``agent_name`` is a case-insensitive substring, ``tag`` an exact
    tag match. ``limit`` caps the most-unused-steps list (steps whose
    retrieval contributed least, worst first).
    """
    selected = [
        t for t in traces
        if (agent_name is None
            or agent_name.lower() in t.agent_name.lower())
        and (tag is None or tag in t.tags)
    ]
    pairs = [
        (t, s, _step_stats(s))
        for t in selected for s in t.steps if s.type == StepType.output
    ]

    by_agent = []
    for agent in sorted({t.agent_name for t, _, _ in pairs}):
        agent_pairs = [p for p in pairs if p[0].agent_name == agent]
        by_agent.append({"agent_name": agent, **_summarise(agent_pairs)})
    # Worst utilisation first (the tuning candidates); agents with no
    # retrieved evidence sort last, never as worst.
    by_agent.sort(key=lambda r: (
        r["utilisation_rate"] is None,
        r["utilisation_rate"] if r["utilisation_rate"] is not None else 0,
        r["agent_name"],
    ))

    def _row(trace, step, stats):
        preview = step.content
        if len(preview) > _PREVIEW_CHARS:
            preview = preview[:_PREVIEW_CHARS].rstrip() + "…"
        judged = bool(step.judge_result
                      and step.judge_result.passed is not None)
        return {
            "trace_id": trace.id,
            "agent_name": trace.agent_name,
            "step_id": step.id,
            "content_preview": preview,
            "chunks": stats["chunks"],
            "used_chunks": stats["used"],
            "unused_chunks": stats["unused"],
            "utilisation_rate": (
                round(stats["used"] / stats["chunks"], 3)
                if stats["chunks"] else None),
            "judged": judged,
            "flagged": bool(judged and step.judge_result.passed is False),
        }

    wasteful = sorted(
        (p for p in pairs if p[2]["unused"] > 0),
        key=lambda p: (-p[2]["unused"], p[2]["used"] / p[2]["chunks"]),
    )

    return {
        "total_traces": len(selected),
        **_summarise(pairs),
        "chunks_per_output_step": distribution(
            [stats["chunks"] for _, _, stats in pairs], ndigits=1),
        "by_agent": by_agent,
        "most_unused_steps": [_row(t, s, stats)
                              for t, s, stats in wasteful[:limit]],
        "note": (
            "A chunk counts as used when at least two of its content "
            "tokens appear in the answer (one for very short chunks). "
            "Lexical overlap, not semantic use: paraphrased evidence "
            "can count as unused. Utilisation is null when no evidence "
            "was retrieved."
        ),
    }
