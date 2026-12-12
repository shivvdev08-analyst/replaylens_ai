"""PostgreSQL store: same interface as SQLite, opt-in via database URL.

The integration tests need a real PostgreSQL and are skipped unless
REPLAYLENS_TEST_DATABASE_URL points at a throwaway database, e.g.
    REPLAYLENS_TEST_DATABASE_URL=postgresql://localhost/replaylens_test pytest
They truncate the ReplayLens tables first, so never point them at data
you care about. The store-selection tests always run.
"""
import os

import pytest
from fastapi.testclient import TestClient

from app.main import build_store, create_app
from app.store import SqliteStore, Store

TEST_URL = os.environ.get("REPLAYLENS_TEST_DATABASE_URL")
requires_pg = pytest.mark.skipif(
    not TEST_URL,
    reason="set REPLAYLENS_TEST_DATABASE_URL to run PostgreSQL integration tests",
)

EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase."
]


def test_build_store_defaults_to_in_memory():
    assert isinstance(build_store(), Store)


def test_build_store_sqlite_when_path_given(tmp_path):
    store = build_store(db_path=tmp_path / "x.db")
    assert isinstance(store, SqliteStore)
    store.close()


@requires_pg
def _clean_client(seed=False):
    import psycopg

    with psycopg.connect(TEST_URL) as conn:
        conn.execute(
            "DROP TABLE IF EXISTS regression_runs, regression_tests, "
            "steps, traces CASCADE"
        )
        conn.commit()
    return TestClient(create_app(seed=seed, database_url=TEST_URL))


@requires_pg
def test_postgres_round_trip_survives_restart():
    client = _clean_client()
    assert client.get("/health").json()["store"] == "postgresql"

    trace = client.post("/traces", json={
        "agent_name": "document-qa-agent",
        "input": "What is the refund policy?",
    }).json()
    for content in (
        "Customers can request a full refund within 30 days of purchase.",
        "You can get a full refund within 90 days on every plan.",
    ):
        r = client.post(f"/traces/{trace['id']}/steps", json={
            "type": "output", "content": content,
            "evidence_chunks": EVIDENCE, "latency_ms": 500, "cost": 0.002,
        })
        assert r.status_code == 201
    assert client.post(f"/traces/{trace['id']}/judge").json()["status"] == "flagged"
    reg = client.post(f"/traces/{trace['id']}/regression-test", json={}).json()
    assert reg["flagged_claims"]
    run = client.post(f"/regression-tests/{reg['id']}/run", json={
        "content": "Customers can request a full refund within 30 days of purchase.",
    })
    assert run.status_code == 201 and run.json()["passed"] is True

    # "Restart": a brand-new app instance over the same database.
    restarted = TestClient(create_app(seed=False, database_url=TEST_URL))
    traces = restarted.get("/traces").json()
    assert len(traces) == 1
    fetched = traces[0]
    assert fetched["status"] == "flagged"
    assert [s["content"][:20] for s in fetched["steps"]] == [
        "Customers can reques", "You can get a full r",
    ]
    assert fetched["steps"][0]["judge_result"]["passed"] is True
    assert fetched["steps"][1]["judge_result"]["passed"] is False
    assert fetched["steps"][1]["evidence_chunks"] == EVIDENCE
    # Search/filter works over the PostgreSQL store too.
    assert len(restarted.get("/traces", params={"q": "90 days"}).json()) == 1
    assert restarted.get(
        "/traces", params={"status": "passed"}).json() == []

    tests = restarted.get("/regression-tests").json()
    assert len(tests) == 1 and tests[0]["flagged_claims"]
    runs = restarted.get(f"/regression-tests/{reg['id']}/runs").json()
    assert len(runs) == 1 and runs[0]["passed"] is True
    metrics = restarted.get("/metrics").json()
    assert metrics["total_traces"] == 1
    assert metrics["regression_runs"] == 1
    assert metrics["regression_runs_passed"] == 1


@requires_pg
def test_postgres_seed_not_duplicated_and_step_order_after_restart():
    first = _clean_client(seed=True)
    traces = first.get("/traces").json()
    assert len(traces) == 1 and len(traces[0]["steps"]) == 4

    restarted = TestClient(create_app(seed=True, database_url=TEST_URL))
    traces = restarted.get("/traces").json()
    assert len(traces) == 1  # seed only into an empty store
    trace_id = traces[0]["id"]
    restarted.post(f"/traces/{trace_id}/steps", json={
        "type": "output", "content": "appended after restart",
        "evidence_chunks": ["appended after restart evidence"],
    })
    steps = restarted.get(f"/traces/{trace_id}").json()["steps"]
    assert steps[-1]["content"] == "appended after restart"
    assert len(steps) == 5
