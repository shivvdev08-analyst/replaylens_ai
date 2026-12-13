"""Metrics trend: the same numbers /metrics reports, bucketed over time.

Traces are bucketed by their recorded ``created_at`` (UTC) into day or
hour buckets, so a team can see whether pass rate / groundedness /
latency / cost are improving or regressing after a prompt or model
change. Judging time is not recorded separately, so a trace counts in
the bucket when the run happened, with its current judge outcome --
re-judging an old trace updates its original bucket, which is stated
in the API response. Empty buckets between the first and last trace
are included (a gap is information, not a missing row), capped by
``limit`` most-recent buckets. Quality fields are null for a bucket
with no judged output steps, never an invented 0 or 1.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

BUCKETS = {"day": timedelta(days=1), "hour": timedelta(hours=1)}


def _bucket_start(ts: datetime, bucket: str) -> datetime:
    ts = ts.astimezone(timezone.utc)
    if bucket == "day":
        return ts.replace(hour=0, minute=0, second=0, microsecond=0)
    return ts.replace(minute=0, second=0, microsecond=0)


def metrics_trend(traces, bucket: str = "day", limit: int = 14) -> dict:
    """Bucket ``traces`` chronologically; caller validates bucket/limit."""
    step = BUCKETS[bucket]
    grouped: dict[datetime, list] = {}
    for trace in traces:
        grouped.setdefault(_bucket_start(trace.created_at, bucket), []).append(trace)
    rows = []
    if grouped:
        starts = sorted(grouped)
        # Fill empty buckets between first and last, then keep the most
        # recent ``limit`` so a long history cannot return unbounded rows.
        cursor, filled = starts[0], []
        while cursor <= starts[-1]:
            filled.append(cursor)
            cursor += step
        for start in filled[-limit:]:
            rows.append(_row(start, grouped.get(start, [])))
    return {
        "bucket": bucket,
        "bucketed_by": "trace created_at (UTC); judge outcome is current, "
                       "judging time is not recorded separately",
        "buckets": rows,
    }


def _row(start: datetime, traces) -> dict:
    steps = [s for t in traces for s in t.steps]
    judged = [s for s in steps
              if s.judge_result and s.judge_result.passed is not None]
    flagged = [s for s in judged if s.judge_result.passed is False]
    grounded = [s.judge_result.groundedness_score for s in judged
                if s.judge_result.groundedness_score is not None]
    return {
        "bucket_start": start.isoformat(),
        "traces": len(traces),
        "steps": len(steps),
        "judged_output_steps": len(judged),
        "flagged_steps": len(flagged),
        "flagged_claims": sum(len(s.judge_result.flagged_claims) for s in flagged),
        "pass_rate": (round((len(judged) - len(flagged)) / len(judged), 3)
                      if judged else None),
        "avg_groundedness": (round(sum(grounded) / len(grounded), 3)
                             if grounded else None),
        "avg_latency_ms_per_step": (
            round(sum(s.latency_ms for s in steps) / len(steps), 1)
            if steps else None),
        "total_cost_usd": round(sum(s.cost for s in steps), 6),
    }
