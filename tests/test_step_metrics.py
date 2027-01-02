"""Step-type breakdown (v1.30.0): where latency/cost go by step type,
shares null on zero totals, slowest/most-expensive steps, filters."""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app

EVIDENCE = ["Refund policy: customers can request a full refund "
            "within 30 days of purchase."]
GOOD = "Customers can request a full refund within 30 days of purchase."
BAD = "Customers can request a full refund within 90 days of purchase."


def _client():
    return TestClient(create_app(seed=False))


def _trace(client, agent="agent-a", tags=None, steps=()):
    trace = client.post("/traces", json={
        "agent_name": agent, "input": "What is the refund policy?",
        "tags": tags or []}).json()
    for step in steps:
        client.post(f"/traces/{trace['id']}/steps", json=step)
    return trace


def _by_type(body):
    return {row["type"]: row for row in body["by_type"]}


def test_breakdown_shares_and_distributions():
    client = _client()
    _trace(client, steps=[
        {"type": "prompt", "content": "sys", "latency_ms": 0, "cost": 0},
        {"type": "retrieval", "content": "docs", "latency_ms": 300,
         "cost": 0},
        {"type": "output", "content": GOOD, "evidence_chunks": EVIDENCE,
         "latency_ms": 700, "cost": 0.02},
    ])
    _trace(client, steps=[
        {"type": "retrieval", "content": "docs", "latency_ms": 100,
         "cost": 0},
        {"type": "output", "content": BAD, "evidence_chunks": EVIDENCE,
         "latency_ms": 900, "cost": 0.03},
    ])
    for trace in client.get("/traces").json():
        client.post(f"/traces/{trace['id']}/judge")
    body = client.get("/metrics/steps").json()
    assert body["total_traces"] == 2 and body["total_steps"] == 5
    assert body["total_latency_ms"] == 2000
    assert body["total_cost_usd"] == 0.05
    types = _by_type(body)
    assert [r["type"] for r in body["by_type"]] == [
        "prompt", "tool", "retrieval", "output"]
    assert types["retrieval"]["steps"] == 2
    assert types["retrieval"]["traces"] == 2
    assert types["retrieval"]["latency_share"] == 0.2
    assert types["output"]["latency_share"] == 0.8
    assert types["output"]["cost_share"] == 1.0
    assert types["output"]["avg_latency_ms"] == 800
    assert types["output"]["latency_ms"]["p50"] == 800
    assert types["output"]["judged_steps"] == 2
    assert types["output"]["flagged_steps"] == 1
    assert types["output"]["flagged_claims"] == 1
    # A type with no steps: null averages/distribution, never fake 0s.
    assert types["tool"]["steps"] == 0
    assert types["tool"]["avg_latency_ms"] is None
    assert types["tool"]["latency_ms"]["p50"] is None


def test_slowest_and_most_expensive_steps_with_trace_share():
    client = _client()
    slow = _trace(client, steps=[
        {"type": "retrieval", "content": "docs", "latency_ms": 100,
         "cost": 0.001},
        {"type": "tool", "content": "lookup " + "x" * 200,
         "latency_ms": 900, "cost": 0.009},
    ])
    _trace(client, agent="agent-b", steps=[
        {"type": "output", "content": GOOD, "evidence_chunks": EVIDENCE,
         "latency_ms": 500, "cost": 0.05},
    ])
    body = client.get("/metrics/steps?limit=2").json()
    slowest = body["slowest_steps"]
    assert [s["latency_ms"] for s in slowest] == [900, 500]
    assert slowest[0]["trace_id"] == slow["id"]
    assert slowest[0]["type"] == "tool"
    assert slowest[0]["share_of_trace_latency"] == 0.9
    assert slowest[0]["content_preview"].endswith("…")
    assert len(slowest[0]["content_preview"]) <= 121
    expensive = body["most_expensive_steps"]
    assert [s["cost_usd"] for s in expensive] == [0.05, 0.009]
    assert expensive[0]["share_of_trace_cost"] == 1.0
    assert expensive[0]["judged"] is False


def test_agent_and_tag_filters():
    client = _client()
    _trace(client, agent="rag-agent", tags=["prod"], steps=[
        {"type": "output", "content": GOOD, "evidence_chunks": EVIDENCE,
         "latency_ms": 100, "cost": 0.01}])
    _trace(client, agent="chat-agent", tags=["production"], steps=[
        {"type": "output", "content": GOOD, "evidence_chunks": EVIDENCE,
         "latency_ms": 300, "cost": 0.03}])
    body = client.get("/metrics/steps?agent_name=RAG").json()
    assert body["total_traces"] == 1 and body["total_latency_ms"] == 100
    # Exact tag: prod does not match production.
    body = client.get("/metrics/steps?tag=prod").json()
    assert body["total_traces"] == 1 and body["total_cost_usd"] == 0.01


def test_empty_and_zero_totals_have_null_shares():
    client = _client()
    body = client.get("/metrics/steps").json()
    assert body["total_steps"] == 0
    assert body["slowest_steps"] == []
    assert all(r["latency_share"] is None for r in body["by_type"])
    _trace(client, steps=[{"type": "prompt", "content": "sys"}])
    body = client.get("/metrics/steps").json()
    prompt = _by_type(body)["prompt"]
    assert prompt["steps"] == 1 and prompt["latency_share"] is None
    assert prompt["cost_share"] is None
    assert body["slowest_steps"][0]["share_of_trace_latency"] is None
    assert "not reported" in body["note"]


def test_limit_validation_and_health_version():
    client = _client()
    assert client.get("/metrics/steps?limit=0").status_code == 422
    assert client.get("/metrics/steps?limit=101").status_code == 422
    assert client.get("/health").json()["version"] == __version__
