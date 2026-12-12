"""Multi-agent comparison: GET /agents/comparison aggregates per agent."""
from fastapi.testclient import TestClient

from app.comparison import compare_agents
from app.main import create_app
from app.models import Trace

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]
GROUNDED = "Customers can request a full refund within 30 days of purchase."
HALLUCINATED = "Customers can request a full refund within 90 days of purchase."


def _client() -> TestClient:
    return TestClient(create_app(seed=False))


def _record(client, agent, content, latency=100, cost=0.001, judge=True):
    trace = client.post(
        "/traces", json={"agent_name": agent, "input": "Refund policy?"}
    ).json()
    client.post(
        f"/traces/{trace['id']}/steps",
        json={"type": "output", "content": content,
              "evidence_chunks": EVIDENCE,
              "latency_ms": latency, "cost": cost},
    )
    if judge:
        client.post(f"/traces/{trace['id']}/judge")
    return trace["id"]


def test_comparison_aggregates_per_agent():
    client = _client()
    _record(client, "agent-good", GROUNDED, latency=200, cost=0.002)
    _record(client, "agent-good", GROUNDED, latency=400, cost=0.004)
    _record(client, "agent-bad", HALLUCINATED, latency=100, cost=0.001)
    _record(client, "agent-bad", GROUNDED, latency=100, cost=0.001)

    rows = client.get("/agents/comparison").json()
    assert [r["agent_name"] for r in rows] == ["agent-good", "agent-bad"]
    good, bad = rows
    assert good["traces"] == 2 and good["pass_rate"] == 1.0
    assert good["avg_groundedness"] > 0
    assert good["flagged_claims"] == 0
    assert good["avg_latency_ms_per_trace"] == 300.0
    assert good["total_cost_usd"] == 0.006
    assert good["avg_cost_per_trace_usd"] == 0.003
    assert bad["pass_rate"] == 0.5
    assert bad["flagged_steps"] == 1
    assert bad["failure_types"]["unsupported_number"] == 1
    assert bad["flagged_claims"] == 1


def test_unjudged_agent_has_null_quality_and_sorts_last():
    client = _client()
    _record(client, "agent-unjudged", GROUNDED, judge=False)
    _record(client, "agent-bad", HALLUCINATED)

    rows = client.get("/agents/comparison").json()
    # Even a 0% pass rate ranks above "not judged yet".
    assert [r["agent_name"] for r in rows] == ["agent-bad", "agent-unjudged"]
    unjudged = rows[1]
    assert unjudged["pass_rate"] is None
    assert unjudged["avg_groundedness"] is None
    assert unjudged["judged_output_steps"] == 0


def test_sort_by_latency_and_cost_ascending():
    client = _client()
    _record(client, "slow-cheap", GROUNDED, latency=900, cost=0.001)
    _record(client, "fast-pricey", GROUNDED, latency=100, cost=0.009)

    by_latency = client.get(
        "/agents/comparison", params={"sort": "avg_latency_ms_per_trace"}
    ).json()
    assert [r["agent_name"] for r in by_latency] == ["fast-pricey", "slow-cheap"]
    by_cost = client.get(
        "/agents/comparison", params={"sort": "avg_cost_per_trace_usd"}
    ).json()
    assert [r["agent_name"] for r in by_cost] == ["slow-cheap", "fast-pricey"]


def test_invalid_sort_is_422_and_empty_store_is_empty_list():
    client = _client()
    assert client.get("/agents/comparison").json() == []
    res = client.get("/agents/comparison", params={"sort": "vibes"})
    assert res.status_code == 422


def test_regression_outcomes_attributed_to_agent():
    client = _client()
    trace_id = _record(client, "agent-bad", HALLUCINATED)
    _record(client, "agent-good", GROUNDED)
    test = client.post(f"/traces/{trace_id}/regression-test", json={}).json()
    client.post(f"/regression-tests/{test['id']}/run",
                json={"content": GROUNDED})
    client.post(f"/regression-tests/{test['id']}/run",
                json={"content": HALLUCINATED})

    rows = {r["agent_name"]: r
            for r in client.get("/agents/comparison").json()}
    bad = rows["agent-bad"]
    assert bad["regression_tests"] == 1
    assert bad["regression_runs"] == 2
    assert bad["regression_runs_passed"] == 1
    assert bad["regression_pass_rate"] == 0.5
    assert rows["agent-good"]["regression_pass_rate"] is None


def test_compare_agents_rejects_unknown_sort():
    try:
        compare_agents([Trace(agent_name="a", input="x")], sort="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
