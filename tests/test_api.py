import pytest
from fastapi.testclient import TestClient

from app.main import create_app

EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase. Refunds are processed to the original payment method within "
    "5 to 7 business days after approval."
]


@pytest.fixture()
def client():
    return TestClient(create_app(seed=False))


def _make_trace(client):
    r = client.post("/traces", json={
        "agent_name": "document-qa-agent",
        "input": "What is the refund policy?",
    })
    assert r.status_code == 201
    return r.json()


def _add_output(client, trace_id, content):
    r = client.post(f"/traces/{trace_id}/steps", json={
        "type": "output",
        "content": content,
        "evidence_chunks": EVIDENCE,
        "latency_ms": 500,
        "cost": 0.002,
    })
    assert r.status_code == 201
    return r.json()


def test_ingestion_and_retrieval(client):
    trace = _make_trace(client)
    step = _add_output(
        client, trace["id"],
        "Customers can request a full refund within 30 days of purchase.",
    )
    assert step["trace_id"] == trace["id"]

    listed = client.get("/traces")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    fetched = client.get(f"/traces/{trace['id']}")
    assert fetched.status_code == 200
    assert len(fetched.json()["steps"]) == 1

    assert client.get("/traces/does-not-exist").status_code == 404
    assert client.post("/traces/does-not-exist/steps", json={
        "type": "output", "content": "hi",
    }).status_code == 404


def test_judge_passes_grounded_and_flags_unsupported(client):
    trace = _make_trace(client)
    _add_output(
        client, trace["id"],
        "Customers can request a full refund within 30 days of purchase. "
        "Refunds are processed to the original payment method within "
        "5 to 7 business days after approval.",
    )
    _add_output(
        client, trace["id"],
        "You can get a full refund within 90 days, plus free lifetime "
        "premium support on every plan.",
    )

    r = client.post(f"/traces/{trace['id']}/judge")
    assert r.status_code == 200
    judged = r.json()
    assert judged["status"] == "flagged"

    grounded, unsupported = judged["steps"]
    assert grounded["judge_result"]["passed"] is True
    assert grounded["judge_result"]["flagged_claims"] == []
    assert grounded["judge_result"]["groundedness_score"] > 0.5

    assert unsupported["judge_result"]["passed"] is False
    assert len(unsupported["judge_result"]["flagged_claims"]) >= 1
    reasons = " ".join(
        f["reason"] for f in unsupported["judge_result"]["flagged_claims"]
    )
    assert "90" in reasons  # number not present in evidence


def test_judge_flags_output_without_evidence(client):
    trace = _make_trace(client)
    r = client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "The refund window is generous and unlimited for everyone.",
        "evidence_chunks": [],
    })
    assert r.status_code == 201
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    result = judged["steps"][0]["judge_result"]
    assert result["passed"] is False
    assert result["flagged_claims"]


def test_regression_test_creation_from_flagged_trace(client):
    trace = _make_trace(client)
    _add_output(
        client, trace["id"],
        "You can get a full refund within 90 days on every plan.",
    )
    r = client.post(f"/traces/{trace['id']}/regression-test", json={})
    assert r.status_code == 201
    test = r.json()
    assert test["trace_id"] == trace["id"]
    assert test["input"] == "What is the refund policy?"
    assert test["flagged_claims"]
    assert "evidence" in test["expected_behavior"]

    listed = client.get("/regression-tests")
    assert listed.status_code == 200
    assert len(listed.json()) == 1


def test_metrics(client):
    trace = _make_trace(client)
    _add_output(
        client, trace["id"],
        "Customers can request a full refund within 30 days of purchase.",
    )
    _add_output(
        client, trace["id"],
        "You can get a full refund within 90 days on every plan.",
    )
    client.post(f"/traces/{trace['id']}/judge")
    client.post(f"/traces/{trace['id']}/regression-test", json={})

    m = client.get("/metrics").json()
    assert m["total_traces"] == 1
    assert m["total_steps"] == 2
    assert m["judged_output_steps"] == 2
    assert m["flagged_steps"] == 1
    assert m["pass_rate"] == 0.5
    assert m["avg_latency_ms_per_step"] == 500
    assert m["total_cost_usd"] == pytest.approx(0.004)
    assert m["regression_tests"] == 1
    assert m["failure_types"]["unsupported_claim"] >= 1


def test_seed_demo_trace_is_flagged():
    client = TestClient(create_app(seed=True))
    traces = client.get("/traces").json()
    assert len(traces) == 1
    assert "demo" in traces[0]["agent_name"]
    judged = client.post(f"/traces/{traces[0]['id']}/judge").json()
    outputs = [s for s in judged["steps"] if s["type"] == "output"]
    assert outputs[0]["judge_result"]["passed"] is True
    assert outputs[1]["judge_result"]["passed"] is False


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Replay" in r.text and "Lens" in r.text
