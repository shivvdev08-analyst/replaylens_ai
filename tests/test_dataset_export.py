"""Eval-dataset JSONL export (v1.25.0): traces become labelled rows --
one per output step, oldest first, unjudged never given a fake label."""
import json

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app

EVIDENCE = ["Refund policy: customers can request a full refund "
            "within 30 days of purchase."]


def _client():
    return TestClient(create_app(seed=False))


def _trace(client, agent="qa-agent", tags=None, output=None, judge=True):
    trace = client.post("/traces", json={
        "agent_name": agent, "input": "What is the refund policy?",
        "tags": tags or [],
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "prompt", "content": "Answer from evidence."})
    step = client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": output or
        "Customers can request a full refund within 30 days of purchase.",
        "evidence_chunks": EVIDENCE, "latency_ms": 120, "cost": 0.001,
    }).json()
    if judge:
        client.post(f"/traces/{trace['id']}/judge")
    return trace, step


def _rows(client, path="/dataset/export"):
    res = client.get(path)
    assert res.status_code == 200, res.text
    return res, [json.loads(line) for line in res.text.splitlines()]


def test_judged_rows_one_per_output_step_with_verdict_and_evidence():
    client = _client()
    _trace(client)
    _trace(client, output="Customers can request a refund within 90 days.")
    _trace(client, judge=False)  # unjudged: excluded by default
    res, rows = _rows(client)
    assert res.headers["content-type"].startswith("application/x-ndjson")
    assert "replaylens-dataset.jsonl" in res.headers["content-disposition"]
    assert res.headers["x-replaylens-rows"] == "2"
    assert [r["verdict"] for r in rows] == ["passed", "flagged"]  # oldest first
    assert rows[0]["schema_version"] == 1
    assert rows[0]["evidence_chunks"] == EVIDENCE
    assert rows[0]["judge"]["passed"] is True
    assert rows[1]["judge"]["flagged_claims"][0]["kind"] == "unsupported_number"


def test_verdict_filters_and_unjudged_has_null_judge():
    client = _client()
    _trace(client)
    _trace(client, judge=False)
    _, passed = _rows(client, "/dataset/export?verdict=passed")
    _, unjudged = _rows(client, "/dataset/export?verdict=unjudged")
    _, all_rows = _rows(client, "/dataset/export?verdict=all")
    assert len(passed) == 1 and len(all_rows) == 2
    assert unjudged[0]["verdict"] == "unjudged"
    assert unjudged[0]["judge"] is None  # never an invented label


def test_agent_tag_and_limit_filters():
    client = _client()
    _trace(client, agent="alpha-agent", tags=["prod"])
    _trace(client, agent="beta-agent", tags=["staging"])
    _, by_agent = _rows(client, "/dataset/export?agent_name=ALPHA")
    _, by_tag = _rows(client, "/dataset/export?tag=prod")
    _, limited = _rows(client, "/dataset/export?limit=1")
    assert [r["agent_name"] for r in by_agent] == ["alpha-agent"]
    assert [r["tags"] for r in by_tag] == [["prod"]]
    assert [r["agent_name"] for r in limited] == ["alpha-agent"]  # oldest kept


def test_empty_dataset_is_empty_body_and_bad_verdict_422():
    client = _client()
    res, rows = _rows(client)
    assert rows == [] and res.text == ""
    assert res.headers["x-replaylens-rows"] == "0"
    assert client.get("/dataset/export?verdict=maybe").status_code == 422
    assert client.get("/dataset/export?limit=0").status_code == 422


def test_human_feedback_label_travels_into_row():
    client = _client()
    trace, step = _trace(client)
    client.post(f"/traces/{trace['id']}/steps/{step['id']}/feedback",
                json={"verdict": "agree", "note": "checked"})
    _, rows = _rows(client)
    assert rows[0]["judge"]["human_feedback"] == {
        "verdict": "agree", "note": "checked"}


def test_exported_rows_are_the_redacted_stored_text():
    client = _client()
    trace = client.post("/traces", json={
        "agent_name": "qa-agent",
        "input": "key sk-proj-abcdefghijklmnopqrstuvwxyz0123456789 leaked?",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "Customers can request a full refund within 30 days "
                   "of purchase.",
        "evidence_chunks": EVIDENCE})
    client.post(f"/traces/{trace['id']}/judge")
    res, rows = _rows(client)
    assert "sk-proj-" not in res.text
    assert "[redacted:api_key]" in rows[0]["input"]


def test_health_version():
    assert _client().get("/health").json()["version"] == __version__
