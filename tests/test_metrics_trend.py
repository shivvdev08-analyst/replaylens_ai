"""Metrics trend (v1.13.0): /metrics bucketed by trace created_at."""
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.trend import metrics_trend

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]


def _trace(day_offset, passed, groundedness=0.9, latency=100, cost=0.001):
    created = datetime(2026, 12, 10, 12, tzinfo=timezone.utc) + timedelta(
        days=day_offset)
    step = Step(trace_id="t", type=StepType.output, content="answer",
                latency_ms=latency, cost=cost)
    if passed is not None:
        step.judge_result = JudgeResult(
            step_id=step.id, groundedness_score=groundedness,
            passed=passed,
            flagged_claims=[] if passed else [{
                "claim": "bad", "overlap": 0.1, "reason": "x",
                "kind": "unsupported_number"}])
    return Trace(agent_name="a", input="q", created_at=created, steps=[step])


def test_day_buckets_fill_gaps_and_null_quality_when_unjudged():
    traces = [_trace(0, True), _trace(0, False), _trace(2, None)]
    out = metrics_trend(traces, bucket="day", limit=14)
    assert out["bucket"] == "day"
    assert [b["traces"] for b in out["buckets"]] == [2, 0, 1]  # gap kept
    first, empty, last = out["buckets"]
    assert first["bucket_start"].startswith("2026-12-10T00:00")
    assert first["pass_rate"] == 0.5 and first["flagged_claims"] == 1
    assert first["avg_groundedness"] == 0.9
    assert first["total_cost_usd"] == 0.002
    assert empty["pass_rate"] is None and empty["avg_latency_ms_per_step"] is None
    # Unjudged trace: quality null, never invented 0/1.
    assert last["pass_rate"] is None and last["avg_groundedness"] is None
    assert last["avg_latency_ms_per_step"] == 100


def test_limit_keeps_most_recent_buckets():
    traces = [_trace(d, True) for d in range(5)]
    out = metrics_trend(traces, bucket="day", limit=2)
    assert [b["bucket_start"][:10] for b in out["buckets"]] == [
        "2026-12-13", "2026-12-14"]


def test_hour_buckets_and_empty_input():
    assert metrics_trend([], bucket="day")["buckets"] == []
    out = metrics_trend([_trace(0, True)], bucket="hour")
    assert out["buckets"][0]["bucket_start"].startswith("2026-12-10T12:00")


def test_trend_endpoint_and_validation():
    client = TestClient(create_app(seed=False))
    trace = client.post("/traces", json={
        "agent_name": "agent-v1", "input": "Refund policy?"}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "Customers can request a full refund within 90 days "
                   "of purchase.",
        "evidence_chunks": EVIDENCE, "latency_ms": 300, "cost": 0.003})
    client.post(f"/traces/{trace['id']}/judge")
    res = client.get("/metrics/trend")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["bucket"] == "day" and len(body["buckets"]) == 1
    row = body["buckets"][0]
    assert row["traces"] == 1 and row["pass_rate"] == 0.0
    assert row["flagged_steps"] == 1 and row["total_cost_usd"] == 0.003
    assert client.get("/metrics/trend?bucket=week").status_code == 422
    assert client.get("/metrics/trend?limit=0").status_code == 422
    assert client.get("/metrics/trend?limit=91").status_code == 422
    assert client.get("/health").json()["version"] == __version__
