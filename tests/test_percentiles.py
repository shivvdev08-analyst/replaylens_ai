"""Latency/cost percentiles (v1.17.0): p50/p95/p99 per trace.

Averages hide the tail, so /metrics reports per-trace latency/cost
distributions and agent comparison reports p50/p95 with p95 sorts.
"""
import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.percentiles import distribution, percentile


def _client() -> TestClient:
    return TestClient(create_app(seed=False))


def _trace(client, agent, steps):
    """steps: list of (latency_ms, cost); empty = step-less trace."""
    trace = client.post(
        "/traces", json={"agent_name": agent, "input": "Refund policy?"}
    ).json()
    for latency, cost in steps:
        client.post(
            f"/traces/{trace['id']}/steps",
            json={"type": "output", "content": "Answer.",
                  "latency_ms": latency, "cost": cost},
        )
    return trace["id"]


def test_percentile_linear_interpolation():
    assert percentile([], 95) is None
    assert percentile([42], 50) == 42
    assert percentile([42], 99) == 42
    assert percentile([100, 200], 50) == 150
    values = list(range(1, 101))  # 1..100
    assert percentile(values, 50) == 50.5
    assert percentile(values, 95) == pytest.approx(95.05)
    assert percentile(values, 0) == 1
    assert percentile(values, 100) == 100
    with pytest.raises(ValueError):
        percentile(values, 101)


def test_distribution_empty_is_nulls_not_zeros():
    assert distribution([]) == {
        "count": 0, "min": None, "p50": None, "p95": None,
        "p99": None, "max": None,
    }


def test_metrics_distribution_uses_per_trace_totals():
    client = _client()
    # Trace totals: 100, 200 (two steps), 1000 ms — the slow tail run.
    _trace(client, "agent-a", [(100, 0.001)])
    _trace(client, "agent-a", [(120, 0.001), (80, 0.001)])
    _trace(client, "agent-a", [(1000, 0.01)])
    _trace(client, "agent-a", [])  # step-less: excluded, not a 0 ms run

    metrics = client.get("/metrics").json()
    latency = metrics["latency_ms_per_trace"]
    assert latency["count"] == 3
    assert latency["min"] == 100 and latency["max"] == 1000
    assert latency["p50"] == 200
    # p95 interpolates toward the tail, well above the 433 ms average.
    assert latency["p95"] == 920.0
    assert latency["p99"] == 984.0
    cost = metrics["cost_usd_per_trace"]
    assert cost["count"] == 3 and cost["p50"] == 0.002
    assert cost["max"] == 0.01


def test_metrics_distribution_empty_store():
    metrics = _client().get("/metrics").json()
    assert metrics["latency_ms_per_trace"]["count"] == 0
    assert metrics["latency_ms_per_trace"]["p95"] is None
    assert metrics["cost_usd_per_trace"]["p50"] is None


def test_comparison_p95_and_sort():
    client = _client()
    # steady: every run 300 ms. spiky: usually 100 ms, one 5000 ms run —
    # its p50 beats steady, its tail is far worse.
    for _ in range(4):
        _trace(client, "steady", [(300, 0.003)])
    for _ in range(9):
        _trace(client, "spiky", [(100, 0.001)])
    _trace(client, "spiky", [(5000, 0.05)])
    _trace(client, "no-steps", [])

    rows = {r["agent_name"]: r
            for r in client.get("/agents/comparison").json()}
    assert rows["steady"]["p50_latency_ms_per_trace"] == 300
    assert rows["steady"]["p95_latency_ms_per_trace"] == 300
    assert rows["spiky"]["p50_latency_ms_per_trace"] == 100
    assert rows["spiky"]["p95_latency_ms_per_trace"] > 2000
    assert rows["spiky"]["p95_cost_per_trace_usd"] > 0.02
    # Nothing reported -> null tail, never 0 ms "fastest".
    assert rows["no-steps"]["p95_latency_ms_per_trace"] is None

    by_p95 = client.get(
        "/agents/comparison?sort=p95_latency_ms_per_trace").json()
    assert [r["agent_name"] for r in by_p95] == [
        "steady", "spiky", "no-steps"]  # null sorts last
    by_cost = client.get(
        "/agents/comparison?sort=p95_cost_per_trace_usd").json()
    assert by_cost[0]["agent_name"] == "steady"
    assert by_cost[-1]["agent_name"] == "no-steps"


def test_health_version():
    assert _client().get("/health").json()["version"] == __version__
