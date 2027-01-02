"""Tag summary (v1.26.0): tagged groups compared side by side --
pass rate/groundedness per tag, multi-tag traces counted in each tag,
unjudged tags null and last on quality sort."""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app

EVIDENCE = ["Refund policy: customers can request a full refund "
            "within 30 days of purchase."]
GOOD = "Customers can request a full refund within 30 days of purchase."
BAD = "Customers can request a full refund within 90 days of purchase."


def _client():
    return TestClient(create_app(seed=False))


def _trace(client, tags, answer=None, agent="agent-a", judge=True):
    trace = client.post("/traces", json={
        "agent_name": agent, "input": "What is the refund policy?",
        "tags": tags}).json()
    if answer is not None:
        client.post(f"/traces/{trace['id']}/steps", json={
            "type": "output", "content": answer,
            "evidence_chunks": EVIDENCE, "latency_ms": 100, "cost": 0.01})
        if judge:
            client.post(f"/traces/{trace['id']}/judge")
    return trace


def test_per_tag_pass_rate_and_flagged_claims():
    client = _client()
    _trace(client, ["prod"], GOOD)
    _trace(client, ["prod"], BAD)
    _trace(client, ["prompt-v2"], GOOD, agent="agent-b")
    body = client.get("/tags").json()
    assert body["total_tags"] == 2 and body["total_traces"] == 3
    assert body["untagged_traces"] == 0
    prod, v2 = body["tags"]  # most traces first
    assert prod["tag"] == "prod" and prod["traces"] == 2
    assert prod["pass_rate"] == 0.5
    assert prod["judged_output_steps"] == 2
    assert prod["passed_steps"] == 1 and prod["flagged_steps"] == 1
    assert prod["flagged_claims"] == 1
    assert prod["avg_groundedness"] is not None
    assert prod["total_latency_ms"] == 200
    assert prod["total_cost_usd"] == 0.02
    assert v2["tag"] == "prompt-v2" and v2["pass_rate"] == 1.0
    assert v2["agents"] == ["agent-b"]


def test_multi_tag_trace_counts_in_each_tag_and_untagged_reported():
    client = _client()
    _trace(client, ["prod", "experiment"], GOOD)
    _trace(client, [], GOOD)
    body = client.get("/tags").json()
    assert body["total_traces"] == 2 and body["untagged_traces"] == 1
    assert {t["tag"]: t["traces"] for t in body["tags"]} == {
        "prod": 1, "experiment": 1}
    assert "counts once in each tag" in body["note"]


def test_unjudged_tag_null_quality_and_last_on_pass_rate_sort():
    client = _client()
    _trace(client, ["unjudged"], GOOD, judge=False)
    _trace(client, ["bad"], BAD)
    _trace(client, ["good"], GOOD)
    body = client.get("/tags?sort=pass_rate").json()
    assert [t["tag"] for t in body["tags"]] == ["good", "bad", "unjudged"]
    unjudged = body["tags"][-1]
    assert unjudged["pass_rate"] is None
    assert unjudged["avg_groundedness"] is None
    assert unjudged["judged_output_steps"] == 0


def test_sort_flagged_claims_limit_and_invalid_sort():
    client = _client()
    _trace(client, ["a"], BAD)
    _trace(client, ["b"], BAD)
    _trace(client, ["b"], BAD)
    body = client.get("/tags?sort=flagged_claims&limit=1").json()
    assert body["total_tags"] == 2 and body["returned"] == 1
    assert body["tags"][0]["tag"] == "b"
    assert body["tags"][0]["flagged_claims"] == 2
    assert client.get("/tags?sort=nope").status_code == 422
    assert client.get("/tags?limit=0").status_code == 422


def test_empty_and_version():
    client = _client()
    body = client.get("/tags").json()
    assert body["total_tags"] == 0 and body["tags"] == []
    assert client.get("/health").json()["version"] == __version__
