"""Dashboard improvement tests.

The dashboard is a single static page; these tests pin the contract it
depends on: the served HTML contains the new panels/renderers, and the
API payloads they consume (metrics failure_types, trace steps with
judge results, regression run history) carry the fields the page reads.
"""
from fastapi.testclient import TestClient

from app.main import create_app


def _judged_demo_client():
    client = TestClient(create_app(seed=True))
    trace = client.get("/traces").json()[0]
    client.post(f"/traces/{trace['id']}/judge")
    return client, trace["id"]


def test_dashboard_serves_insight_panels():
    html = TestClient(create_app(seed=True)).get("/").text
    # Failure-kind breakdown panel + renderer
    assert 'id="failure-breakdown"' in html
    assert "renderFailureBreakdown" in html
    assert "failure_types" in html
    # Per-trace summary strip + renderer
    assert 'id="detail-summary"' in html
    assert "renderTraceSummary" in html
    # Regression run history + active-trace highlight fix
    assert "run-history" in html
    assert "data-trace-id" in html


def test_metrics_failure_types_feed_breakdown():
    client, _ = _judged_demo_client()
    failure_types = client.get("/metrics").json()["failure_types"]
    # Total plus one count per kind — exactly what the bars render.
    assert failure_types["unsupported_claim"] >= 1
    for kind in (
        "invented_entity", "unsupported_number", "missing_evidence",
        "low_overlap", "llm_flagged",
    ):
        assert kind in failure_types
    assert failure_types["unsupported_number"] >= 1  # seeded 90-day claim


def test_trace_payload_feeds_summary_strip():
    client, trace_id = _judged_demo_client()
    trace = client.get(f"/traces/{trace_id}").json()
    assert trace["steps"]
    for step in trace["steps"]:
        assert "latency_ms" in step and "cost" in step
    judged = [s for s in trace["steps"] if s["judge_result"]]
    assert judged
    for step in judged:
        result = step["judge_result"]
        assert "flagged_claims" in result
        assert "groundedness_score" in result
        assert result["judge"]  # summary names the judge that ran


def test_run_history_payload_feeds_dashboard():
    client, trace_id = _judged_demo_client()
    test = client.post(f"/traces/{trace_id}/regression-test", json={}).json()
    client.post(
        f"/regression-tests/{test['id']}/run",
        json={"content": "Customers can request a full refund within "
                         "30 days of purchase."},
    )
    runs = client.get(f"/regression-tests/{test['id']}/runs").json()
    assert len(runs) == 1
    run = runs[0]
    # Fields the history list renders.
    for field in ("passed", "created_at", "content",
                  "repeated_flagged_claims"):
        assert field in run
    assert run["judge_result"]["judge"]
    assert "flagged_claims" in run["judge_result"]
