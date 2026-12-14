"""Latency/cost distributions: percentiles, not just averages.

An average hides the tail: one 30-second run among ninety-nine fast ones
barely moves the mean, but it is the run users remember. Observability
tools therefore report p50 (typical), p95 and p99 (tail) alongside the
average. ReplayLens computes them over per-trace totals (sum of the
steps' reported latency/cost), because a trace is one agent run — the
unit a user experiences and pays for.

Method: linear interpolation between closest ranks (the NumPy/Excel
default), so p50 of [100, 200] is 150. Honest scope: values are whatever
the agent reported per step; traces with no steps carry no reported
latency/cost and are excluded rather than counted as 0 ms / $0 runs,
and an empty distribution reports null percentiles, never invented 0s.
With very few traces p95/p99 are just near the max — the count is
reported so nobody over-reads a tail from three samples.
"""
from __future__ import annotations

import math
from collections.abc import Iterable


def percentile(values: Iterable[float], q: float) -> float | None:
    """The q-th percentile (q in 0..100) by linear interpolation.

    Returns None for no values; a single value is every percentile.
    """
    if not 0 <= q <= 100:
        raise ValueError(f"percentile q must be 0..100, got {q}")
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (q / 100) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[int(rank)])
    fraction = rank - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def distribution(values: Iterable[float], ndigits: int = 1) -> dict:
    """count/min/p50/p95/p99/max summary; nulls when there is no data."""
    vals = list(values)
    if not vals:
        return {"count": 0, "min": None, "p50": None, "p95": None,
                "p99": None, "max": None}
    return {
        "count": len(vals),
        "min": round(min(vals), ndigits),
        "p50": round(percentile(vals, 50), ndigits),
        "p95": round(percentile(vals, 95), ndigits),
        "p99": round(percentile(vals, 99), ndigits),
        "max": round(max(vals), ndigits),
    }


def trace_totals(traces, field: str) -> list[float]:
    """Per-trace sum of a step field ('latency_ms' or 'cost').

    Traces with no steps are excluded: they reported nothing, which is
    not the same as a run that took 0 ms.
    """
    return [
        sum(getattr(s, field) for s in t.steps)
        for t in traces if t.steps
    ]
