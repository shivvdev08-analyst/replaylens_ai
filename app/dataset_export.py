"""Eval-dataset export: recorded traces as JSONL training/eval rows.

One row per output step -- the unit the judge actually scores -- with the
trace input, the answer, its retrieved evidence, and the judge verdict
(scores, flagged claims, human feedback label when present). This turns
production traces into a dataset for offline evaluation, judge
calibration, or fine-tuning data preparation without scraping the UI.

Honest scope: rows are exactly what was stored (already secret/PII
redacted at ingestion when redaction is on); unjudged steps carry a null
judge block and verdict "unjudged" rather than an invented label. The
default verdict filter is "judged", because an eval dataset needs labels.
"""
from __future__ import annotations

import json

from .models import StepType, Trace

VERDICTS = ("judged", "passed", "flagged", "unjudged", "all")
SCHEMA_VERSION = 1


def _verdict(step) -> str:
    result = step.judge_result
    if result is None or result.passed is None:
        return "unjudged"
    return "passed" if result.passed else "flagged"


def _matches(verdict: str, wanted: str) -> bool:
    if wanted == "all":
        return True
    if wanted == "judged":
        return verdict in ("passed", "flagged")
    return verdict == wanted


def dataset_rows(
    traces: list[Trace],
    agent_name: str | None = None,
    tag: str | None = None,
    verdict: str = "judged",
    limit: int = 1000,
) -> list[dict]:
    """Build dataset rows oldest first (stable dataset order).

    ``traces`` arrive newest first from the store; a dataset should not
    reshuffle just because newer traces were recorded, so rows are
    emitted in recorded order and ``limit`` keeps the oldest rows.
    Filters: agent-name substring (case-insensitive), exact tag, and
    verdict (judged/passed/flagged/unjudged/all).
    """
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
    needle = (agent_name or "").strip().lower()
    wanted_tag = (tag or "").strip().lower()
    rows: list[dict] = []
    for trace in reversed(traces):
        if needle and needle not in trace.agent_name.lower():
            continue
        if wanted_tag and wanted_tag not in trace.tags:
            continue
        for step in trace.steps:
            if step.type != StepType.output:
                continue
            step_verdict = _verdict(step)
            if not _matches(step_verdict, verdict):
                continue
            result = step.judge_result
            rows.append({
                "schema_version": SCHEMA_VERSION,
                "trace_id": trace.id,
                "step_id": step.id,
                "agent_name": trace.agent_name,
                "tags": list(trace.tags),
                "created_at": trace.created_at.isoformat(),
                "input": trace.input,
                "output": step.content,
                "evidence_chunks": list(step.evidence_chunks),
                "latency_ms": step.latency_ms,
                "cost_usd": step.cost,
                "verdict": step_verdict,
                "judge": None if result is None else {
                    "name": result.judge,
                    "passed": result.passed,
                    "groundedness_score": result.groundedness_score,
                    "relevance_score": result.relevance_score,
                    "instruction_following_score":
                        result.instruction_following_score,
                    "flagged_claims": [
                        {"claim": f.claim, "kind": f.kind,
                         "reason": f.reason, "overlap": f.overlap}
                        for f in result.flagged_claims
                    ],
                    "human_feedback": (
                        None if result.human_feedback is None else {
                            "verdict": result.human_feedback.verdict,
                            "note": result.human_feedback.note,
                        }
                    ),
                },
            })
            if len(rows) >= limit:
                return rows
    return rows


def to_jsonl(rows: list[dict]) -> str:
    """Serialise rows as JSON Lines (one JSON object per line).

    An empty dataset is an empty body, not a placeholder row -- a
    consumer counting lines gets the true row count.
    """
    return "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    )
