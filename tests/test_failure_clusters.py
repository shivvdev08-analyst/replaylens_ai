"""Failure clusters (v1.23.0): repeated flagged claims grouped into
triage items -- same claim across traces is one bug, different numbers
stay separate, regression-test coverage is reported."""
from fastapi.testclient import TestClient

from app import __version__
from app.failures import normalize_claim
from app.main import create_app

EVIDENCE = ["Refund policy: customers can request a full refund "
            "within 30 days of purchase."]


def _client():
    return TestClient(create_app(seed=False))


def _judged(client, answer, agent="agent-a", tags=None):
    body = {"agent_name": agent, "input": "What is the refund policy?"}
    if tags:
        body["tags"] = tags
    trace = client.post("/traces", json=body).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": answer, "evidence_chunks": EVIDENCE})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["status"] == "flagged", judged
    return judged


def test_normalize_folds_case_space_punctuation_keeps_numbers():
    assert normalize_claim("  Refund  within 90 DAYS. ") == \
        "refund within 90 days"
    assert normalize_claim("refund within 90 days") != \
        normalize_claim("refund within 60 days")


def test_same_claim_across_traces_clusters_once():
    client = _client()
    _judged(client, "Customers can request a full refund within 90 days "
                    "of purchase.")
    _judged(client, "customers can request a full refund within 90 days "
                    "of purchase", agent="agent-b")
    _judged(client, "Customers can request a full refund within 60 days "
                    "of purchase.")
    body = client.get("/failures").json()
    assert body["total_flagged_claims"] == 3
    assert body["total_clusters"] == 2
    top = body["clusters"][0]
    assert top["kind"] == "unsupported_number"
    assert top["occurrences"] == 2 and top["trace_count"] == 2
    assert top["agents"] == ["agent-a", "agent-b"]
    assert len(top["trace_ids"]) == 2
    assert top["first_seen"] <= top["last_seen"]
    assert top["covered_by_regression_test"] is False
    assert body["clusters"][1]["occurrences"] == 1  # 60 days separate


def test_regression_test_coverage_reported():
    client = _client()
    trace = _judged(client, "Customers can request a full refund within "
                            "90 days of purchase.")
    _judged(client, "Customers can request a full refund within 90 days "
                    "of purchase.")
    test = client.post(f"/traces/{trace['id']}/regression-test",
                       json={}).json()
    top = client.get("/failures").json()["clusters"][0]
    assert top["covered_by_regression_test"] is True
    assert top["regression_test_ids"] == [test["id"]]


def test_filters_kind_agent_tag_min_occurrences_limit():
    client = _client()
    _judged(client, "Customers can request a full refund within 90 days "
                    "of purchase.", tags=["prod"])
    _judged(client, "Customers can request a full refund through AcmePay "
                    "within 30 days of purchase.",
            agent="agent-b", tags=["staging"])
    by_kind = client.get("/failures",
                         params={"kind": "invented_entity"}).json()
    assert by_kind["total_clusters"] == 1
    assert by_kind["clusters"][0]["agents"] == ["agent-b"]
    assert client.get("/failures", params={
        "agent_name": "AGENT-A"}).json()["total_clusters"] == 1
    assert client.get("/failures", params={
        "tag": "prod"}).json()["total_clusters"] == 1
    assert client.get("/failures", params={
        "min_occurrences": 2}).json()["total_clusters"] == 0
    limited = client.get("/failures", params={"limit": 1}).json()
    assert limited["total_clusters"] == 2 and limited["returned"] == 1
    assert client.get("/failures",
                      params={"kind": "bogus"}).status_code == 422
    assert client.get("/failures",
                      params={"limit": 0}).status_code == 422


def test_empty_and_unjudged_are_zero_not_invented():
    client = _client()
    body = client.get("/failures").json()
    assert body["total_flagged_claims"] == 0
    assert body["clusters"] == []
    trace = client.post("/traces", json={
        "agent_name": "a", "input": "q"}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": "Refund within 90 days.",
        "evidence_chunks": EVIDENCE})  # recorded, never judged
    assert client.get("/failures").json()["total_clusters"] == 0
    assert client.get("/health").json()["version"] == __version__
