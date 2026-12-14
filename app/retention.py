"""Trace deletion and retention purge.

Traces contain prompts, retrieved evidence and outputs, so operators need a
real delete, not just redaction at ingestion: a user asking for their data
to be removed, or a retention policy ("keep 30 days"), must remove the
trace AND everything derived from it. Regression tests/runs copy the trace
input and flagged claims, so they are deleted with the trace -- keeping them
would keep the very text the delete was meant to erase. The counts are
returned so the caller can see exactly what was removed.

Purge is dry-run by default: it reports what WOULD be deleted (trace ids,
cutoff) and deletes nothing until ``dry_run`` is explicitly false. A
retention job that silently deletes on a typo'd parameter is worse than one
that needs a second, deliberate call.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .models import Trace


def purge_candidates(
    traces: list[Trace],
    *,
    older_than_days: int,
    agent_name: str | None = None,
    now: datetime | None = None,
) -> tuple[datetime, list[Trace]]:
    """Traces created strictly before the cutoff, oldest first.

    ``created_at`` may be timezone-aware (normal) or naive (hand-imported);
    naive values are read as UTC rather than crashing the purge. The agent
    filter is a case-insensitive substring, matching trace search.
    """
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    cutoff = now - timedelta(days=older_than_days)
    needle = (agent_name or "").strip().lower()

    def created(trace: Trace) -> datetime:
        ts = trace.created_at
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)

    matched = [
        t for t in traces
        if created(t) < cutoff
        and (not needle or needle in t.agent_name.lower())
    ]
    matched.sort(key=created)
    return cutoff, matched
