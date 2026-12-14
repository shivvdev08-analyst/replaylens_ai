"""Failure clustering: group repeated flagged claims into triage items.

``/metrics`` counts flagged claims by kind, but triage needs the actual
recurring failures: the same invented "90 days" claim across forty traces
is one bug, not forty. This module groups every flagged claim by
(kind, normalised claim text) and reports occurrences, distinct traces
and agents, first/last seen, and whether a regression test already
covers the claim -- so the top uncovered cluster is the next thing to
fix and convert into a regression test.

Normalisation is deliberately conservative: case, whitespace and
trailing sentence punctuation are folded, but numbers and entities are
kept, so "refund within 90 days" and "refund within 60 days" stay
separate clusters (they are different wrong answers). Paraphrases of
the same failure do not cluster together; this is exact-claim grouping,
not semantic clustering, and the response says so.
"""
from __future__ import annotations

import re
from collections import OrderedDict

from .models import RegressionTest, Trace

FAILURE_KINDS = frozenset({
    "invented_entity", "unsupported_number", "missing_evidence",
    "low_overlap", "low_relevance", "instruction_violation",
    "negation_mismatch", "llm_flagged", "unsupported_claim",
})

MAX_TRACE_IDS = 20
MAX_REASONS = 3


def normalize_claim(claim: str) -> str:
    """Fold case/whitespace/trailing punctuation; keep numbers/entities."""
    text = re.sub(r"\s+", " ", claim.strip().casefold())
    return text.strip(" \"'").rstrip(".!?")


def cluster_failures(
    traces: list[Trace],
    regression_tests: list[RegressionTest],
    *,
    kind: str | None = None,
    agent_name: str | None = None,
    tag: str | None = None,
    min_occurrences: int = 1,
    limit: int = 20,
) -> dict:
    """Cluster flagged claims across traces, most frequent first."""
    # Regression tests store flagged claim text (not kind), so coverage
    # matches on normalised claim text alone.
    covering: dict[str, list[str]] = {}
    for test in regression_tests:
        for claim in test.flagged_claims:
            covering.setdefault(normalize_claim(claim), []).append(test.id)

    clusters: OrderedDict[tuple[str, str], dict] = OrderedDict()
    total = 0
    # Oldest first so first_seen/last_seen and the exemplar claim (the
    # most recent wording) fall out of a single pass.
    for trace in sorted(traces, key=lambda t: t.created_at):
        if agent_name and agent_name.casefold() not in trace.agent_name.casefold():
            continue
        if tag and tag not in trace.tags:
            continue
        for step in trace.steps:
            result = step.judge_result
            if not result:
                continue
            for flagged in result.flagged_claims:
                if kind and flagged.kind != kind:
                    continue
                total += 1
                key = (flagged.kind, normalize_claim(flagged.claim))
                cluster = clusters.get(key)
                if cluster is None:
                    cluster = clusters[key] = {
                        "kind": flagged.kind,
                        "claim": flagged.claim,
                        "occurrences": 0,
                        "_trace_ids": OrderedDict(),
                        "_agents": set(),
                        "_reasons": OrderedDict(),
                        "first_seen": trace.created_at,
                        "last_seen": trace.created_at,
                    }
                cluster["claim"] = flagged.claim  # most recent wording
                cluster["occurrences"] += 1
                cluster["_trace_ids"][trace.id] = None
                cluster["_agents"].add(trace.agent_name)
                cluster["_reasons"][flagged.reason] = None
                cluster["last_seen"] = trace.created_at

    rows = []
    for (cluster_kind, normalized), cluster in clusters.items():
        if cluster["occurrences"] < min_occurrences:
            continue
        trace_ids = list(reversed(cluster["_trace_ids"]))  # newest first
        test_ids = covering.get(normalized, [])
        rows.append({
            "kind": cluster_kind,
            "claim": cluster["claim"],
            "occurrences": cluster["occurrences"],
            "trace_count": len(trace_ids),
            "trace_ids": trace_ids[:MAX_TRACE_IDS],
            "trace_ids_truncated": len(trace_ids) > MAX_TRACE_IDS,
            "agents": sorted(cluster["_agents"]),
            "reasons": list(reversed(cluster["_reasons"]))[:MAX_REASONS],
            "first_seen": cluster["first_seen"].isoformat(),
            "last_seen": cluster["last_seen"].isoformat(),
            "covered_by_regression_test": bool(test_ids),
            "regression_test_ids": test_ids,
        })
    rows.sort(key=lambda r: (r["occurrences"], r["trace_count"],
                             r["last_seen"]), reverse=True)
    return {
        "total_flagged_claims": total,
        "total_clusters": len(rows),
        "returned": min(len(rows), limit),
        "clusters": rows[:limit],
        "note": (
            "Clusters group the same flagged claim (kind + normalised "
            "text: case/whitespace/trailing punctuation folded, numbers "
            "and entities kept). Paraphrases of one failure stay "
            "separate; this is exact-claim grouping, not semantic "
            "clustering. first_seen/last_seen are trace recorded times."
        ),
    }
