"""SQLite persistence: traces, judge results, and regression tests must
survive a restart (a fresh app object on the same database file)."""
from fastapi.testclient import TestClient

from app.main import create_app

EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase."
]


def _client(db_path, seed=False):
    return TestClient(create_app(seed=seed, db_path=db_path))


def test_traces_judge_results_and_regression_tests_survive_restart(tmp_path):
    db = tmp_path / "replaylens.db"
    client = _client(db)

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
    reg = client.post(f"/traces/{trace['id']}/regression-test", json={})
    assert reg.status_code == 201
    assert reg.json()["flagged_claims"]  # judged copy, not the stale one

    # "Restart": a brand-new app instance over the same database file.
    restarted = _client(db)
    traces = restarted.get("/traces").json()
    assert len(traces) == 1
    fetched = traces[0]
    assert fetched["id"] == trace["id"]
    assert fetched["status"] == "flagged"
    # Step order (replay sequence) and judge results are preserved.
    assert [s["content"][:20] for s in fetched["steps"]] == [
        "Customers can reques", "You can get a full r",
    ]
    assert fetched["steps"][0]["judge_result"]["passed"] is True
    assert fetched["steps"][1]["judge_result"]["passed"] is False
    assert fetched["steps"][1]["evidence_chunks"] == EVIDENCE

    tests = restarted.get("/regression-tests").json()
    assert len(tests) == 1
    assert tests[0]["trace_id"] == trace["id"]
    assert tests[0]["flagged_claims"]

    metrics = restarted.get("/metrics").json()
    assert metrics["total_traces"] == 1
    assert metrics["flagged_steps"] == 1
    assert metrics["pass_rate"] == 0.5


def test_demo_seed_is_not_duplicated_on_restart(tmp_path):
    db = tmp_path / "replaylens.db"
    first = _client(db, seed=True)
    assert len(first.get("/traces").json()) == 1

    restarted = _client(db, seed=True)
    traces = restarted.get("/traces").json()
    assert len(traces) == 1
    assert "demo" in traces[0]["agent_name"]
    assert len(traces[0]["steps"]) == 4


def test_steps_added_after_restart_keep_replay_order(tmp_path):
    db = tmp_path / "replaylens.db"
    client = _client(db)
    trace = client.post("/traces", json={
        "agent_name": "agent", "input": "q",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "prompt", "content": "first step",
    })

    restarted = _client(db)
    restarted.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": "second step",
        "evidence_chunks": ["second step evidence"],
    })
    steps = restarted.get(f"/traces/{trace['id']}").json()["steps"]
    assert [s["content"] for s in steps] == ["first step", "second step"]
