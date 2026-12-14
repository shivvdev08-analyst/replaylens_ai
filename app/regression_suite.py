"""Regression suite runner: every saved failure, one call.

Running regression tests one at a time does not answer the CI question
"did this prompt/model change re-break anything we already fixed?" The
suite runner takes a candidate answer per regression test (keyed by test
id -- ReplayLens still does not call the agent; candidates are supplied,
e.g. collected by a CI job that ran the fixed agent over each saved
input), runs each through the same single-test runner, persists every
run, and reports one suite verdict.

Honesty rules, mirroring the quality gate:
- A selected test with no candidate is ``skipped_missing_candidate``,
  never silently passed; the suite is ``incomplete``, not passed.
- An empty selection is ``empty`` and not passed -- no tests is not
  evidence of no regressions.
- Candidate ids that match no selected test are rejected by the caller
  before anything runs, so a typo'd id cannot silently drop a test.
- ``pass_rate`` is over tests actually run, and null when none ran.
"""
from __future__ import annotations

from .models import RegressionRunCreate, RegressionTest
from .regression import run_regression_test


def select_tests(
    tests: list[RegressionTest], agent_name: str | None
) -> list[RegressionTest]:
    """Tests in the suite: all of them, optionally one agent (substring)."""
    if not agent_name:
        return list(tests)
    needle = agent_name.lower()
    return [t for t in tests if needle in t.agent_name.lower()]


def unknown_candidate_ids(
    selected: list[RegressionTest], candidates: dict
) -> list[str]:
    """Candidate ids naming no selected test (typos, stale ids, or tests
    excluded by the agent filter) -- sorted for a stable error message."""
    known = {t.id for t in selected}
    return sorted(cid for cid in candidates if cid not in known)


def suite_status(total: int, failed: int, skipped: int) -> str:
    if total == 0:
        return "empty"
    if failed:
        return "failed"
    if skipped:
        return "incomplete"
    return "passed"


def run_regression_suite(
    selected: list[RegressionTest],
    candidates: dict[str, RegressionRunCreate],
    *,
    evidence_for,
    judge,
    redact,
    redact_all,
    persist,
) -> dict:
    """Run every selected test that has a candidate; persist each run.

    ``evidence_for(test)`` supplies default evidence (the original
    trace's); an explicit candidate ``evidence_chunks`` overrides it,
    exactly as in the single-test endpoint. ``redact``/``redact_all``
    scrub candidate text/evidence before storage, and ``persist(run)``
    stores the run and returns the stored copy.
    """
    results = []
    passed = failed = skipped = 0
    for test in selected:
        candidate = candidates.get(test.id)
        if candidate is None:
            skipped += 1
            results.append({
                "regression_test_id": test.id,
                "agent_name": test.agent_name,
                "status": "skipped_missing_candidate",
                "run": None,
            })
            continue
        evidence = (
            candidate.evidence_chunks
            if candidate.evidence_chunks is not None
            else evidence_for(test)
        )
        run = persist(run_regression_test(
            test, redact(candidate.content), redact_all(evidence), judge))
        if run.passed:
            passed += 1
        else:
            failed += 1
        results.append({
            "regression_test_id": test.id,
            "agent_name": test.agent_name,
            "status": "passed" if run.passed else "failed",
            "run": run.model_dump(mode="json"),
        })
    run_count = passed + failed
    status = suite_status(len(selected), failed, skipped)
    return {
        "status": status,
        "suite_passed": status == "passed",
        "total_selected": len(selected),
        "run_count": run_count,
        "passed": passed,
        "failed": failed,
        "skipped_missing_candidate": skipped,
        "pass_rate": (passed / run_count) if run_count else None,
        "results": results,
        "note": (
            "Candidates are supplied by the caller; ReplayLens does not "
            "call the agent. A test with no candidate is skipped and "
            "makes the suite incomplete, never passed."
        ),
    }
