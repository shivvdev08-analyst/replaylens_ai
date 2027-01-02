"""Python instrumentation client (v1.15.0): sdk/replaylens_client.py records
traces/steps over the HTTP API — timed steps, failure recording, API key,
honest errors — verified against a fake transport and the real API."""
import sys
import urllib.error
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sdk"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from replaylens_client import ReplayLensClient, ReplayLensError  # noqa: E402

from app import __version__
from app.main import create_app  # noqa: E402

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]


def _fake_transport(calls, status=201):
    def transport(method, path, payload, headers):
        calls.append((method, path, payload, headers))
        if path == "/traces":
            return status, {"id": "trace123", "agent_name": payload["agent_name"],
                            "input": payload["input"], "steps": []}
        if path.endswith("/judge"):
            return 200, {"id": "trace123", "status": "passed", "steps": []}
        return status, {"id": "step1", **(payload or {})}
    return transport


def _api_client():
    """Client whose transport is the real FastAPI app (in-process)."""
    api = TestClient(create_app(seed=False))

    def transport(method, path, payload, headers):
        response = api.request(method, path, json=payload, headers=headers)
        return response.status_code, response.json()

    return ReplayLensClient(transport=transport), api


def test_trace_context_records_steps_and_judges_on_exit():
    calls = []
    client = ReplayLensClient(base_url="http://example.test:8000/",
                              api_key="secret",
                              transport=_fake_transport(calls))
    with client.trace("agent-a", "What is the refund policy?",
                      judge_on_exit=True) as rec:
        rec.prompt("Answer from evidence only.")
        with rec.timed_step("output") as step:
            step.content = "Customers can request a full refund within " \
                           "30 days of purchase."
            step.evidence_chunks = EVIDENCE
            step.cost = 0.0021
    assert rec.trace_id == "trace123"
    assert rec.judged["status"] == "passed"
    assert [c[1] for c in calls] == [
        "/traces", "/traces/trace123/steps", "/traces/trace123/steps",
        "/traces/trace123/judge"]
    output = calls[2][2]
    assert output["type"] == "output" and output["cost"] == 0.0021
    assert output["latency_ms"] >= 0  # measured, not invented
    assert all(c[3]["X-API-Key"] == "secret" for c in calls)
    assert client.base_url == "http://example.test:8000"  # slash stripped


def test_timed_step_latency_override_and_failure_recording():
    calls = []
    client = ReplayLensClient(api_key="", transport=_fake_transport(calls))
    rec = client.start_trace("agent-a", "q?")
    with rec.timed_step("tool") as step:
        step.content = "lookup done"
        step.latency_ms = 123.0
    assert calls[-1][2]["latency_ms"] == 123.0
    assert "X-API-Key" not in calls[-1][3]

    with pytest.raises(RuntimeError, match="boom"):
        with rec.timed_step("retrieval"):
            raise RuntimeError("boom")
    failed = calls[-1][2]
    assert failed["type"] == "retrieval"
    assert failed["content"] == "retrieval step failed: RuntimeError: boom"


def test_validation_happens_before_any_http_call():
    calls = []
    client = ReplayLensClient(transport=_fake_transport(calls))
    with pytest.raises(ValueError):
        client.start_trace("", "q?")
    rec = client.start_trace("agent-a", "q?")
    calls.clear()
    for bad in (lambda: rec.step("thinking", "x"),
                lambda: rec.output("  "),
                lambda: rec.output("x", latency_ms=-1),
                lambda: rec.output("x", cost=float("nan"))):
        with pytest.raises(ValueError):
            bad()
    assert calls == []
    with pytest.raises(ValueError):
        ReplayLensClient(base_url="localhost:8000")


def test_http_and_connection_errors_are_actionable():
    def not_found(method, path, payload, headers):
        return 404, {"detail": "trace not found"}

    client = ReplayLensClient(transport=not_found)
    with pytest.raises(ReplayLensError, match="HTTP 404: trace not found") \
            as caught:
        client.get_trace("missing")
    assert caught.value.status == 404

    def unreachable(method, path, payload, headers):
        raise urllib.error.URLError("connection refused")

    client = ReplayLensClient(base_url="http://127.0.0.1:9",
                              transport=unreachable)
    with pytest.raises(ReplayLensError, match="Is the server running"):
        client.health()


def test_env_defaults(monkeypatch):
    monkeypatch.setenv("REPLAYLENS_URL", "http://env.test:9000/")
    monkeypatch.setenv("REPLAYLENS_API_KEY", "env-key")
    client = ReplayLensClient(transport=_fake_transport([]))
    assert client.base_url == "http://env.test:9000"
    assert client.api_key == "env-key"
    assert ReplayLensClient(api_key="",
                            transport=_fake_transport([])).api_key == ""


def test_client_against_real_api_grounded_and_flagged():
    client, _api = _api_client()
    with client.trace("agent-a", "What is the refund policy?",
                      judge_on_exit=True) as rec:
        rec.prompt("Answer from evidence only.")
        rec.output("Customers can request a full refund within 30 days "
                   "of purchase.", evidence_chunks=EVIDENCE, latency_ms=42)
    assert rec.judged["status"] == "passed"

    with client.trace("agent-a", "What is the refund policy?",
                      judge_on_exit=True) as bad:
        bad.output("Customers can request a full refund within 90 days "
                   "of purchase.", evidence_chunks=EVIDENCE)
    assert bad.judged["status"] == "flagged"
    test = bad.create_regression_test()
    assert test["flagged_claims"]
    assert client.list_traces(flagged_only=True)[0]["id"] == bad.trace_id
    assert client.metrics()["total_traces"] == 2
    assert bad.export()["format"] == "replaylens-trace"


def test_instrumented_example_end_to_end():
    import instrumented_agent

    client, _api = _api_client()
    judged = instrumented_agent.run(client)
    assert judged["status"] == "passed"
    assert [s["type"] for s in judged["steps"]] == [
        "prompt", "retrieval", "output"]
    flagged = instrumented_agent.run(client, hallucinate=True,
                                     regression=True)
    assert flagged["status"] == "flagged"
    kinds = [f["kind"] for s in flagged["steps"]
             for f in (s.get("judge_result") or {}).get("flagged_claims", [])]
    assert kinds == ["unsupported_number"]


def test_health_version():
    client, _api = _api_client()
    assert client.health()["version"] == __version__
