"""Regression-test health (v1.38.0): never-run/failing/stale/healthy."""
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import JudgeResult, RegressionRun, RegressionTest
from app.regression_health import regression_health

NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)


def _test(agent="rag-agent", age_days=40, input="refund window?"):
    return RegressionTest(
        trace_id="trace-1", agent_name=agent, input=input,
        expected_behavior="answer from evidence",
        judge_criteria="no unsupported claims",
        flagged_claims=["90 days"],
        created_at=NOW - timedelta(days=age_days))


def _run(test, passed, days_ago):
    return RegressionRun(
        regression_test_id=test.id, trace_id=test.trace_id,
        content="candidate", judge_result=JudgeResult(step_id="s1"),
        passed=passed, created_at=NOW - timedelta(days=days_ago))


def test_statuses_and_counts_sum_to_total():
    never, failing, stale, healthy = (_test(), _test(), _test(), _test())
    runs = [
        _run(failing, True, 10), _run(failing, False, 2),
        _run(failing, False, 1),
        _run(stale, True, 45),
        _run(healthy, False, 5), _run(healthy, True, 1),
    ]
    result = regression_health(
        [never, failing, stale, healthy], runs, now=NOW)
    assert result["verdict"] == "attention_needed"
    assert result["tests"] == 4
    assert (result["never_run"], result["failing"], result["stale"],
            result["healthy"]) == (1, 1, 1, 1)
    assert result["needs_attention"] == 3
    assert result["healthy_rate"] == 0.25
    # Attention order: failing, then never-run, then stale.
    assert [a["status"] for a in result["attention"]] == [
        "failing", "never_run", "stale"]
    by_id = {a["test_id"]: a for a in result["attention"]}
    assert by_id[failing.id]["consecutive_failures"] == 2
    assert by_id[failing.id]["pass_rate"] == round(1 / 3, 3)
    # Never run: null pass rate / last run, never an invented 0%.
    assert by_id[never.id]["pass_rate"] is None
    assert by_id[never.id]["last_run_at"] is None
    assert by_id[never.id]["days_since_last_run"] is None


def test_old_failure_later_passed_is_not_failing():
    test = _test()
    result = regression_health(
        [test], [_run(test, False, 20), _run(test, True, 1)], now=NOW)
    assert result["verdict"] == "healthy"
    assert result["healthy"] == 1 and result["attention"] == []


def test_failing_and_old_is_failing_but_flagged_stale():
    test = _test()
    result = regression_health([test], [_run(test, False, 90)], now=NOW)
    row = result["attention"][0]
    assert row["status"] == "failing" and row["stale"] is True
    assert result["stale"] == 0  # not double-counted
    # A wider stale window reclassifies a passed-but-old test.
    passed_old = _test()
    wide = regression_health([passed_old], [_run(passed_old, True, 45)],
                             stale_days=60, now=NOW)
    assert wide["healthy"] == 1 and wide["stale"] == 0


def test_no_tests_is_not_healthy():
    result = regression_health([], [], now=NOW)
    assert result["verdict"] == "no_tests"
    assert result["healthy_rate"] is None
    assert result["tests"] == 0 and result["attention"] == []


def test_agent_filter_and_by_agent():
    a, b = _test(agent="rag-agent"), _test(agent="support-agent")
    runs = [_run(a, True, 1)]
    result = regression_health([a, b], runs, agent_name="RAG", now=NOW)
    assert result["tests"] == 1 and result["healthy"] == 1
    both = regression_health([a, b], runs, now=NOW)
    # Worst agent (support: never run) first.
    assert both["by_agent"][0]["agent_name"] == "support-agent"
    assert both["by_agent"][0]["never_run"] == 1


def test_future_dated_run_age_clamps_to_zero():
    test = _test(age_days=0)
    run = _run(test, True, -3)  # clock skew / hand-edited import
    result = regression_health([test], [run], now=NOW)
    assert result["healthy"] == 1


def test_endpoint_end_to_end():
    client = TestClient(create_app(seed=False))
    assert client.get("/health").json()["version"] == __version__
    empty = client.get("/regression-tests/health").json()
    assert empty["verdict"] == "no_tests"

    trace = client.post("/traces", json={
        "agent_name": "rag-agent",
        "input": "What is the refund window?"}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "Customers can request a refund within 90 days.",
        "evidence_chunks": [
            "Customers can request a full refund within 30 days "
            "of purchase."]})
    client.post(f"/traces/{trace['id']}/judge")
    test = client.post(
        f"/traces/{trace['id']}/regression-test", json={}).json()

    health = client.get("/regression-tests/health").json()
    assert health["never_run"] == 1
    assert health["attention"][0]["test_id"] == test["id"]

    client.post(f"/regression-tests/{test['id']}/run", json={
        "content": "Customers can request a full refund within "
                   "30 days of purchase."})
    health = client.get("/regression-tests/health").json()
    assert health["verdict"] == "healthy" and health["healthy"] == 1
    assert client.get(
        "/regression-tests/health?stale_days=0").status_code == 422
