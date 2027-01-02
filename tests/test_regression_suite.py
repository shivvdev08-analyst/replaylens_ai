"""Regression suite runner (v1.24.0): all saved failures, one call --
missing candidates make the suite incomplete (never passed), unknown
candidate ids are rejected before anything runs, empty is not passed."""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.regression_suite import suite_status

EVIDENCE = ["Refund policy: customers can request a full refund "
            "within 30 days of purchase."]
GOOD = "Customers can request a full refund within 30 days of purchase."
BAD = "Customers can request a full refund within 90 days of purchase."


def _client():
    return TestClient(create_app(seed=False))


def _make_test(client, agent="agent-a"):
    trace = client.post("/traces", json={
        "agent_name": agent, "input": "What is the refund policy?"}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": BAD, "evidence_chunks": EVIDENCE})
    client.post(f"/traces/{trace['id']}/judge")
    return client.post(
        f"/traces/{trace['id']}/regression-test", json={}).json()


def test_suite_status_rules():
    assert suite_status(0, 0, 0) == "empty"
    assert suite_status(2, 0, 0) == "passed"
    assert suite_status(2, 1, 0) == "failed"
    assert suite_status(2, 0, 1) == "incomplete"
    assert suite_status(2, 1, 1) == "failed"


def test_all_candidates_pass_suite_passes_and_persists():
    client = _client()
    t1, t2 = _make_test(client), _make_test(client, agent="agent-b")
    body = client.post("/regression-tests/run-all", json={
        "candidates": {t1["id"]: {"content": GOOD},
                       t2["id"]: {"content": GOOD}}}).json()
    assert body["status"] == "passed" and body["suite_passed"] is True
    assert body["total_selected"] == 2 and body["run_count"] == 2
    assert body["passed"] == 2 and body["pass_rate"] == 1.0
    assert [r["status"] for r in body["results"]] == ["passed", "passed"]
    # Runs persisted in each test's history, like single-test runs.
    assert len(client.get(
        f"/regression-tests/{t1['id']}/runs").json()) == 1
    assert client.get("/metrics").json()["regression_runs_passed"] == 2


def test_repeated_claim_fails_suite():
    client = _client()
    t1, t2 = _make_test(client), _make_test(client)
    body = client.post("/regression-tests/run-all", json={
        "candidates": {t1["id"]: {"content": GOOD},
                       t2["id"]: {"content": BAD}}}).json()
    assert body["status"] == "failed" and body["suite_passed"] is False
    assert body["passed"] == 1 and body["failed"] == 1
    assert body["pass_rate"] == 0.5
    failed = [r for r in body["results"] if r["status"] == "failed"][0]
    assert failed["run"]["repeated_flagged_claims"]


def test_missing_candidate_is_incomplete_never_passed():
    client = _client()
    t1, _t2 = _make_test(client), _make_test(client)
    body = client.post("/regression-tests/run-all", json={
        "candidates": {t1["id"]: {"content": GOOD}}}).json()
    assert body["status"] == "incomplete"
    assert body["suite_passed"] is False
    assert body["skipped_missing_candidate"] == 1
    assert body["pass_rate"] == 1.0  # over runs only; suite still not passed
    skipped = [r for r in body["results"]
               if r["status"] == "skipped_missing_candidate"][0]
    assert skipped["run"] is None


def test_unknown_candidate_id_rejected_before_any_run():
    client = _client()
    t1 = _make_test(client)
    res = client.post("/regression-tests/run-all", json={
        "candidates": {t1["id"]: {"content": GOOD},
                       "no-such-test": {"content": GOOD}}})
    assert res.status_code == 422
    assert "no-such-test" in res.json()["detail"]
    # Nothing ran: no persisted run for the valid test either.
    assert client.get(f"/regression-tests/{t1['id']}/runs").json() == []


def test_agent_filter_selects_subset():
    client = _client()
    t1 = _make_test(client, agent="refund-agent")
    _make_test(client, agent="shipping-agent")
    body = client.post("/regression-tests/run-all", json={
        "agent_name": "REFUND",
        "candidates": {t1["id"]: {"content": GOOD}}}).json()
    assert body["total_selected"] == 1 and body["status"] == "passed"
    # A candidate for the filtered-out test is unknown to this suite.
    other = client.get("/regression-tests").json()[1]
    res = client.post("/regression-tests/run-all", json={
        "agent_name": "refund",
        "candidates": {other["id"]: {"content": GOOD}}})
    assert res.status_code == 422


def test_empty_suite_is_not_passed():
    client = _client()
    body = client.post("/regression-tests/run-all", json={}).json()
    assert body["status"] == "empty" and body["suite_passed"] is False
    assert body["total_selected"] == 0 and body["pass_rate"] is None
    assert client.get("/health").json()["version"] == __version__
