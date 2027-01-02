"""Trace export/import (v1.12.0): versioned JSON envelope, fresh IDs on
import, status derived from judge results rather than trusted."""
import copy

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]
HALLUCINATED = "Customers can request a full refund within 90 days of purchase."


def _client() -> TestClient:
    return TestClient(create_app(seed=False))


def _record_judged(client) -> str:
    trace = client.post(
        "/traces", json={"agent_name": "agent-v1", "input": "Refund policy?"}
    ).json()
    client.post(
        f"/traces/{trace['id']}/steps",
        json={"type": "output", "content": HALLUCINATED,
              "evidence_chunks": EVIDENCE, "latency_ms": 300, "cost": 0.003},
    )
    client.post(f"/traces/{trace['id']}/judge")
    return trace["id"]


def test_export_import_round_trip_with_fresh_ids():
    client = _client()
    original_id = _record_judged(client)

    exported = client.get(f"/traces/{original_id}/export")
    assert exported.status_code == 200
    envelope = exported.json()
    assert envelope["format"] == "replaylens-trace"
    assert envelope["format_version"] == 1
    assert envelope["trace"]["id"] == original_id

    imported = client.post("/traces/import", json=envelope)
    assert imported.status_code == 201, imported.text
    copy_trace = imported.json()
    assert copy_trace["id"] != original_id
    assert copy_trace["agent_name"] == "agent-v1"
    assert copy_trace["status"] == "flagged"
    assert len(copy_trace["steps"]) == 1
    step = copy_trace["steps"][0]
    assert step["trace_id"] == copy_trace["id"]
    assert step["content"] == HALLUCINATED
    assert step["evidence_chunks"] == EVIDENCE
    assert step["latency_ms"] == 300 and step["cost"] == 0.003
    # Judge result preserved and re-pointed at the new step id.
    assert step["judge_result"]["step_id"] == step["id"]
    assert step["judge_result"]["passed"] is False
    assert step["judge_result"]["flagged_claims"][0]["kind"] == (
        "unsupported_number"
    )
    # Original untouched; both traces now listed.
    assert len(client.get("/traces").json()) == 2
    assert client.get(f"/traces/{original_id}").json()["status"] == "flagged"


def test_import_derives_status_instead_of_trusting_file():
    client = _client()
    envelope = client.get(
        f"/traces/{_record_judged(client)}/export"
    ).json()
    envelope["trace"]["status"] = "passed"  # hand-edited lie
    imported = client.post("/traces/import", json=envelope).json()
    assert imported["status"] == "flagged"


def test_import_unjudged_keeps_recorded_status():
    client = _client()
    envelope = {
        "format": "replaylens-trace",
        "format_version": 1,
        "trace": {
            "agent_name": "agent-x",
            "input": "Hi?",
            "status": "completed",
            "steps": [{"type": "output", "content": "Hello."}],
        },
    }
    imported = client.post("/traces/import", json=envelope)
    assert imported.status_code == 201, imported.text
    assert imported.json()["status"] == "completed"
    assert imported.json()["steps"][0]["judge_result"] is None


def test_import_rejects_wrong_format_and_version():
    client = _client()
    base = {
        "format": "replaylens-trace",
        "format_version": 1,
        "trace": {"agent_name": "a", "input": "i", "steps": []},
    }
    wrong_format = copy.deepcopy(base)
    wrong_format["format"] = "something-else"
    res = client.post("/traces/import", json=wrong_format)
    assert res.status_code == 422
    assert "format must be" in res.json()["detail"]

    wrong_version = copy.deepcopy(base)
    wrong_version["format_version"] = 99
    res = client.post("/traces/import", json=wrong_version)
    assert res.status_code == 422
    assert "format_version" in res.json()["detail"]
    assert client.get("/traces").json() == []


def test_import_rejects_out_of_range_judge_scores():
    client = _client()
    envelope = {
        "format": "replaylens-trace",
        "format_version": 1,
        "trace": {
            "agent_name": "a",
            "input": "i",
            "steps": [{
                "type": "output",
                "content": "Answer.",
                "judge_result": {
                    "step_id": "old",
                    "groundedness_score": 7.5,
                    "passed": True,
                },
            }],
        },
    }
    res = client.post("/traces/import", json=envelope)
    assert res.status_code == 422
    assert "groundedness_score" in res.json()["detail"]
    assert client.get("/traces").json() == []


def test_export_unknown_trace_404_and_health_version():
    client = _client()
    assert client.get("/traces/nope/export").status_code == 404
    assert client.get("/health").json()["version"] == __version__
