"""Trace deletion + retention purge (v1.20.0): cascading delete of
derived regression tests/runs, dry-run-by-default purge."""
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import Trace

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]


def _client(**kwargs):
    app = create_app(seed=False, **kwargs)
    return app, TestClient(app)


def _trace_with_regression(client):
    trace = client.post("/traces", json={
        "agent_name": "agent-a", "input": "What is the refund policy?",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "Customers can request a full refund within 90 days.",
        "evidence_chunks": EVIDENCE})
    client.post(f"/traces/{trace['id']}/judge")
    test = client.post(
        f"/traces/{trace['id']}/regression-test", json={}).json()
    client.post(f"/regression-tests/{test['id']}/run", json={
        "content": "Customers can request a full refund within 30 days "
                   "of purchase."})
    return trace["id"], test["id"]


def test_delete_cascades_to_steps_regression_tests_and_runs():
    _, client = _client()
    trace_id, test_id = _trace_with_regression(client)
    other = client.post("/traces", json={
        "agent_name": "agent-b", "input": "keep me"}).json()

    res = client.delete(f"/traces/{trace_id}")
    assert res.status_code == 200
    body = res.json()
    assert body["deleted"] is True and body["steps"] == 1
    assert body["regression_tests"] == 1 and body["regression_runs"] == 1

    assert client.get(f"/traces/{trace_id}").status_code == 404
    assert client.get("/regression-tests").json() == []
    assert client.get(f"/regression-tests/{test_id}/runs").status_code == 404
    # The unrelated trace is untouched.
    assert client.get(f"/traces/{other['id']}").status_code == 200


def test_delete_missing_trace_is_404_not_silent_success():
    _, client = _client()
    trace_id, _ = _trace_with_regression(client)
    assert client.delete(f"/traces/{trace_id}").status_code == 200
    assert client.delete(f"/traces/{trace_id}").status_code == 404
    assert client.delete("/traces/does-not-exist").status_code == 404


def _add_old(app, agent, days_ago):
    trace = Trace(agent_name=agent, input="old question",
                  created_at=datetime.now(timezone.utc)
                  - timedelta(days=days_ago))
    return app.state.store.add_trace(trace)


def test_purge_is_dry_run_by_default_and_deletes_nothing():
    app, client = _client()
    old = _add_old(app, "agent-a", 40)
    _add_old(app, "agent-a", 2)  # recent: never matched

    res = client.post("/traces/purge", json={"older_than_days": 30})
    assert res.status_code == 200
    body = res.json()
    assert body["dry_run"] is True and body["matched_traces"] == 1
    assert body["trace_ids"] == [old.id] and body["deleted_traces"] == 0
    assert client.get(f"/traces/{old.id}").status_code == 200


def test_purge_deletes_only_when_dry_run_false_and_agent_filter():
    app, client = _client()
    a = _add_old(app, "agent-a", 40)
    b = _add_old(app, "agent-b", 40)
    recent = _add_old(app, "agent-a", 1)

    body = client.post("/traces/purge", json={
        "older_than_days": 30, "agent_name": "AGENT-A",
        "dry_run": False}).json()
    assert body["deleted_traces"] == 1 and body["trace_ids"] == [a.id]
    assert client.get(f"/traces/{a.id}").status_code == 404
    assert client.get(f"/traces/{b.id}").status_code == 200
    assert client.get(f"/traces/{recent.id}").status_code == 200


def test_purge_rejects_non_positive_retention():
    _, client = _client()
    assert client.post("/traces/purge", json={
        "older_than_days": 0, "dry_run": False}).status_code == 422


def test_delete_persists_in_sqlite(tmp_path):
    db = str(tmp_path / "replaylens.db")
    _, client = _client(db_path=db)
    trace_id, _ = _trace_with_regression(client)
    assert client.delete(f"/traces/{trace_id}").status_code == 200

    _, reopened = _client(db_path=db)
    assert reopened.get(f"/traces/{trace_id}").status_code == 404
    assert reopened.get("/regression-tests").json() == []
    assert reopened.get("/health").json()["version"] == __version__
