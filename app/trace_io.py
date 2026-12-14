"""Trace export / import: share one recorded run as a single JSON file.

Export wraps a trace in a versioned envelope so the format can evolve
without silently misreading old files. Import is the inverse, with two
deliberate choices:

- IDs are never reused. The imported trace and its steps get fresh IDs
  (judge results are re-pointed at the new step IDs), so importing the
  same file twice — or into the instance it came from — creates a copy
  instead of overwriting or colliding with the original.
- Status is derived, not trusted. If the file carries judge results,
  the imported status is recomputed from them (any failed step ->
  "flagged", otherwise judged -> "passed"); a hand-edited file cannot
  label a flagged run "passed". Unjudged imports keep their recorded
  status.

Judge scores outside 0..1 are rejected: they cannot come from a real
export, and accepting them would poison metrics averages.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .models import Step, Trace, TraceImportCreate

EXPORT_FORMAT = "replaylens-trace"
EXPORT_FORMAT_VERSION = 1


def build_export(trace: Trace) -> dict:
    """Versioned JSON envelope for one trace (steps + judge results)."""
    return {
        "format": EXPORT_FORMAT,
        "format_version": EXPORT_FORMAT_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "trace": trace.model_dump(mode="json"),
    }


def materialize_import(payload: TraceImportCreate) -> Trace:
    """Build a fresh trace from an import payload.

    Raises ValueError with a caller-facing message for a wrong format,
    an unsupported format version, or out-of-range judge scores.
    """
    if payload.format != EXPORT_FORMAT:
        raise ValueError(
            f"format must be {EXPORT_FORMAT!r}, got {payload.format!r}"
        )
    if payload.format_version != EXPORT_FORMAT_VERSION:
        raise ValueError(
            f"unsupported format_version {payload.format_version}; "
            f"this ReplayLens reads version {EXPORT_FORMAT_VERSION}"
        )

    trace = Trace(
        agent_name=payload.trace.agent_name,
        input=payload.trace.input,
        status=payload.trace.status,
        tags=list(payload.trace.tags),
    )
    for imported in payload.trace.steps:
        step = Step(
            trace_id=trace.id,
            type=imported.type,
            content=imported.content,
            evidence_chunks=list(imported.evidence_chunks),
            latency_ms=imported.latency_ms,
            cost=imported.cost,
        )
        if imported.judge_result is not None:
            result = imported.judge_result.model_copy(deep=True)
            for field in (
                "groundedness_score",
                "relevance_score",
                "instruction_following_score",
            ):
                value = getattr(result, field)
                if value is not None and not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"judge {field} must be between 0 and 1, got {value}"
                    )
            for flag in result.flagged_claims:
                if not 0.0 <= flag.overlap <= 1.0:
                    raise ValueError(
                        f"flagged claim overlap must be between 0 and 1, "
                        f"got {flag.overlap}"
                    )
            result.step_id = step.id
            step.judge_result = result
        trace.steps.append(step)

    judged = [
        s.judge_result for s in trace.steps
        if s.judge_result and s.judge_result.passed is not None
    ]
    if judged:
        trace.status = (
            "flagged" if any(r.passed is False for r in judged) else "passed"
        )
    return trace
