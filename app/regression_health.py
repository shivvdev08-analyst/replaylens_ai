"""Regression-test health: is the saved failure suite still alive?

Converting a flagged trace into a regression test only helps if the test
is actually run again. A test that was never run proves nothing, a test
whose latest run failed is an open bug, and a test last run months ago
says nothing about today's prompt/model. This audit classifies every
saved test by its run history:

- ``never_run`` -- created but never verified against a candidate.
- ``failing`` -- the most recent run failed (an old failure that later
  passed is history, not current state).
- ``stale`` -- latest run passed, but longer ago than ``stale_days``.
- ``healthy`` -- latest run passed within the window.

Status priority is never_run > failing > stale > healthy, so the counts
sum to the number of tests; a failing test that is also old still
reports ``stale: true`` per-test, it just is not double-counted.

Honest scope: this reads recorded runs only. ReplayLens does not call
the agent, so "healthy" means the last supplied candidate passed, not
that the live agent is fixed; and a test can be healthy while the
failure it guards has simply never been re-checked against a fresh
candidate -- that is exactly what the stale window is for. With no
tests the verdict is ``no_tests``, never ``healthy``: an empty suite
is not evidence of quality.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

_PREVIEW_CHARS = 120
_STATUS_ORDER = {"failing": 0, "never_run": 1, "stale": 2, "healthy": 3}


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _PREVIEW_CHARS:
        return text[:_PREVIEW_CHARS].rstrip() + "…"
    return text


def _aware(moment: datetime) -> datetime:
    # Persisted timestamps are UTC; a naive value (hand-edited import)
    # is read as UTC rather than crashing the comparison.
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _days_between(now: datetime, then: datetime) -> float:
    # Future-dated records (clock skew, hand-edited import) clamp to 0
    # instead of reporting a negative age.
    return round(max(0.0, (now - _aware(then)).total_seconds() / 86400), 2)


def regression_health(tests, runs, *, stale_days: int = 30,
                      agent_name: str | None = None, limit: int = 20,
                      now: datetime | None = None) -> dict:
    now = _aware(now) if now else datetime.now(timezone.utc)
    if agent_name:
        needle = agent_name.lower()
        tests = [t for t in tests if needle in t.agent_name.lower()]
    runs_by_test: dict[str, list] = defaultdict(list)
    test_ids = {t.id for t in tests}
    for run in runs:
        if run.regression_test_id in test_ids:
            runs_by_test[run.regression_test_id].append(run)

    rows = []
    for test in tests:
        history = sorted(runs_by_test.get(test.id, []),
                         key=lambda r: _aware(r.created_at))
        last = history[-1] if history else None
        days_since_run = (_days_between(now, last.created_at)
                          if last else None)
        stale = bool(last) and days_since_run > stale_days
        if last is None:
            status = "never_run"
        elif not last.passed:
            status = "failing"
        elif stale:
            status = "stale"
        else:
            status = "healthy"
        consecutive_failures = 0
        for run in reversed(history):
            if run.passed:
                break
            consecutive_failures += 1
        passed_runs = sum(1 for r in history if r.passed)
        rows.append({
            "test_id": test.id,
            "trace_id": test.trace_id,
            "agent_name": test.agent_name,
            "input_preview": _preview(test.input),
            "flagged_claims": len(test.flagged_claims),
            "status": status,
            "stale": stale,
            "age_days": _days_between(now, test.created_at),
            "runs": len(history),
            "passed_runs": passed_runs,
            # Null until run: 0% would claim failures that never happened.
            "pass_rate": (round(passed_runs / len(history), 3)
                          if history else None),
            "ever_passed": passed_runs > 0,
            "consecutive_failures": consecutive_failures,
            "last_run_at": (last.created_at.isoformat() if last else None),
            "last_run_passed": last.passed if last else None,
            "days_since_last_run": days_since_run,
        })

    counts = {status: sum(1 for r in rows if r["status"] == status)
              for status in _STATUS_ORDER}
    total = len(rows)
    needs_attention = total - counts["healthy"]

    def attention_key(row):
        # Failing first (longest failure streak, then longest unrun),
        # then never-run oldest test, then stale longest since run.
        wait = (row["days_since_last_run"]
                if row["days_since_last_run"] is not None
                else row["age_days"])
        return (_STATUS_ORDER[row["status"]],
                -row["consecutive_failures"], -wait)

    attention = sorted((r for r in rows if r["status"] != "healthy"),
                       key=attention_key)[:limit]
    by_agent = []
    for agent in sorted({r["agent_name"] for r in rows}):
        agent_rows = [r for r in rows if r["agent_name"] == agent]
        by_agent.append({
            "agent_name": agent,
            "tests": len(agent_rows),
            **{status: sum(1 for r in agent_rows
                           if r["status"] == status)
               for status in _STATUS_ORDER},
        })
    by_agent.sort(key=lambda a: (-(a["tests"] - a["healthy"]),
                                 a["agent_name"]))

    return {
        "verdict": ("no_tests" if total == 0 else
                    "attention_needed" if needs_attention else "healthy"),
        "stale_days": stale_days,
        "tests": total,
        **counts,
        "needs_attention": needs_attention,
        # Null with no tests: an empty suite is not 0% or 100% healthy.
        "healthy_rate": (round(counts["healthy"] / total, 3)
                         if total else None),
        "total_runs": sum(r["runs"] for r in rows),
        "by_agent": by_agent,
        "attention": attention,
        "note": (
            "Status is never_run / failing (latest run failed) / stale "
            f"(latest run passed more than {stale_days} day(s) ago) / "
            "healthy, in that priority, so counts sum to the test total. "
            "Healthy means the last supplied candidate passed recently; "
            "ReplayLens does not call the agent, so it is not proof the "
            "live agent is fixed."
        ),
    }
