"""OpenTelemetry OTLP/JSON import (v1.30.0): external GenAI spans
become replayable traces, our own export round-trips with evidence and
verdict, re-imports dedupe, malformed payloads store nothing."""
import json

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app

EVIDENCE = ("Refund policy: customers can request a full refund "
            "within 30 days of purchase.")
GOOD = "Customers can request a full refund within 30 days of purchase."
BAD = "Customers can request a full refund within 90 days of purchase."
TID = "a" * 32
BASE = 1_760_000_000_000_000_000


def _client():
    return TestClient(create_app(seed=False))


def _attr(key, value):
    if isinstance(value, bool):
        encoded = {"boolValue": value}
    elif isinstance(value, int):
        encoded = {"intValue": str(value)}
    elif isinstance(value, float):
        encoded = {"doubleValue": value}
    elif isinstance(value, list):
        encoded = {"arrayValue": {"values": [
            _attr("", v)["value"] for v in value]}}
    else:
        encoded = {"stringValue": value}
    return {"key": key, "value": encoded}


def _span(span_id, name, start_ms, duration_ms, attrs=None,
          parent=None, status=0, trace_id=TID, events=None):
    span = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "startTimeUnixNano": str(BASE + start_ms * 1_000_000),
        "endTimeUnixNano": str(
            BASE + (start_ms + duration_ms) * 1_000_000),
        "attributes": [_attr(k, v) for k, v in (attrs or {}).items()],
        "status": {"code": status},
    }
    if parent:
        span["parentSpanId"] = parent
    if events:
        span["events"] = events
    return span


def _payload(spans, service="support-agent-service"):
    return {"resourceSpans": [{
        "resource": {"attributes": [_attr("service.name", service)]},
        "scopeSpans": [{"scope": {"name": "otel-genai"}, "spans": spans}],
    }]}


def _genai_payload(answer=GOOD):
    return _payload([
        _span("1" * 16, "invoke_agent support", 0, 900, {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": "support-agent",
            "gen_ai.input.messages": json.dumps([
                {"role": "system", "parts": [
                    {"type": "text", "content": "Be helpful."}]},
                {"role": "user", "parts": [
                    {"type": "text",
                     "content": "What is the refund policy?"}]},
            ]),
        }),
        _span("2" * 16, "retrieval", 10, 40, {
            "gen_ai.operation.name": "retrieval",
        }, parent="1" * 16),
        # Retrieval content rides on the span name fallback below via
        # a documents attribute on a second retrieval span is overkill;
        # instead the first retrieval span carries the chunk as output.
        _span("3" * 16, "chat gpt-x", 100, 640, {
            "gen_ai.operation.name": "chat",
            "gen_ai.output.messages": json.dumps([
                {"role": "assistant", "parts": [
                    {"type": "text", "content": answer}]},
            ]),
            "gen_ai.usage.input_tokens": 200,
            "gen_ai.usage.output_tokens": 50,
        }, parent="1" * 16),
    ])


def test_genai_spans_import_and_judge_with_retrieval_evidence():
    client = _client()
    payload = _genai_payload()
    # Put the retrieved chunk on the retrieval span as documents.
    retrieval = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][1]
    retrieval["attributes"].append(
        _attr("gen_ai.retrieval.documents", [EVIDENCE]))
    res = client.post("/otel/import", json=payload)
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["imported"] == 1 and body["skipped_duplicates"] == 0
    trace = client.get(f"/traces/{body['traces'][0]['trace_id']}").json()
    assert trace["agent_name"] == "support-agent"
    assert trace["input"] == "What is the refund policy?"
    assert trace["status"] == "completed"
    assert "otel-import" in trace["tags"]
    assert f"otel-trace-{TID}" in trace["tags"]
    # Root is not a step; retrieval then output, in start order.
    assert [s["type"] for s in trace["steps"]] == ["retrieval", "output"]
    output = trace["steps"][1]
    assert output["content"] == GOOD
    assert output["latency_ms"] == 640
    # Token counts never become an invented dollar cost.
    assert output["cost"] == 0
    # Evidence recorded on the retrieval span reaches the output step.
    assert output["evidence_chunks"] == [EVIDENCE]
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["status"] == "passed"


def test_reimport_is_skipped_not_duplicated():
    client = _client()
    payload = _genai_payload(BAD)
    first = client.post("/otel/import", json=payload).json()
    second = client.post("/otel/import", json=payload).json()
    assert first["imported"] == 1
    assert second["imported"] == 0
    assert second["skipped_duplicates"] == 1
    assert second["skipped"][0]["source_trace_id"] == TID
    assert len(client.get("/traces").json()) == 1


def test_own_export_round_trips_evidence_and_verdict():
    client = _client()
    trace = client.post("/traces", json={
        "agent_name": "document-qa-agent",
        "input": "What is the refund policy?",
        "tags": ["prod"]}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": BAD, "evidence_chunks": [EVIDENCE],
        "latency_ms": 640, "cost": 0.0021})
    client.post(f"/traces/{trace['id']}/judge")
    exported = client.get(f"/traces/{trace['id']}/otel").json()

    body = client.post("/otel/import", json=exported).json()
    assert body["imported"] == 1
    copy = client.get(f"/traces/{body['traces'][0]['trace_id']}").json()
    assert copy["id"] != trace["id"]
    assert copy["agent_name"] == "document-qa-agent"
    assert copy["input"] == "What is the refund policy?"
    assert "prod" in copy["tags"] and "otel-import" in copy["tags"]
    assert copy["status"] == "flagged"
    step = copy["steps"][0]
    assert step["content"] == BAD
    assert step["evidence_chunks"] == [EVIDENCE]
    assert step["cost"] == 0.0021
    result = step["judge_result"]
    assert result["passed"] is False
    assert result["flagged_claims"][0]["kind"] == "unsupported_number"
    # And the copy itself dedupes on a second import of the export.
    again = client.post("/otel/import", json=exported).json()
    assert again["skipped_duplicates"] == 1


def test_malformed_payloads_rejected_and_nothing_stored():
    client = _client()
    assert client.post("/otel/import", json={}).status_code == 422
    assert client.post(
        "/otel/import", json={"resourceSpans": []}).status_code == 422
    bad_id = _payload([_span("1" * 16, "chat", 0, 5, trace_id="nope")])
    res = client.post("/otel/import", json=bad_id)
    assert res.status_code == 422 and "traceId" in res.json()["detail"]
    backwards = _payload([_span("1" * 16, "chat", 100, -50)])
    assert client.post(
        "/otel/import", json=backwards).status_code == 422
    duplicate = _payload([
        _span("1" * 16, "chat", 0, 5), _span("1" * 16, "chat", 10, 5)])
    res = client.post("/otel/import", json=duplicate)
    assert res.status_code == 422 and "duplicate" in res.json()["detail"]
    assert client.get("/traces").json() == []


def test_multiple_traces_service_fallback_and_error_status():
    client = _client()
    payload = {"resourceSpans": [
        {"resource": {"attributes": [
            _attr("service.name", "billing-agent")]},
         "scopeSpans": [{"spans": [
             _span("1" * 16, "execute_tool refund", 0, 25, {
                 "gen_ai.operation.name": "execute_tool",
                 "gen_ai.tool.name": "issue_refund",
                 "gen_ai.tool.call.arguments": '{"order": 7}',
                 "gen_ai.tool.call.result": "done",
                 "gen_ai.usage.cost": 0.01,
             }, trace_id="b" * 32)]}]},
        {"resource": {"attributes": [
            _attr("service.name", "unknown_service:python")]},
         "scopeSpans": [{"spans": [
             _span("2" * 16, "chat", 0, 25, {
                 "gen_ai.operation.name": "chat",
                 "gen_ai.output.messages": json.dumps([
                     {"role": "assistant", "content": "hi"}]),
             }, status=2, trace_id="c" * 32)]}]},
    ]}
    body = client.post("/otel/import", json=payload).json()
    assert body["imported"] == 2
    traces = {t["agent_name"]: t for t in client.get("/traces").json()}
    tool_trace = traces["billing-agent"]
    # Lone span becomes the single step; tool content shows call+result.
    assert tool_trace["steps"][0]["type"] == "tool"
    assert "issue_refund" in tool_trace["steps"][0]["content"]
    assert tool_trace["steps"][0]["cost"] == 0.01
    error_trace = traces["otel-import"]
    assert error_trace["status"] == "error"
    # A generic ERROR span is not an invented judge verdict.
    assert error_trace["steps"][0]["judge_result"] is None


def test_imported_text_is_redacted_before_storage():
    client = _client()
    payload = _genai_payload(
        "Mail me at person@example.com about the refund within 30 days.")
    body = client.post("/otel/import", json=payload).json()
    trace = client.get(f"/traces/{body['traces'][0]['trace_id']}").json()
    assert "person@example.com" not in trace["steps"][1]["content"]
    assert "[redacted:email]" in trace["steps"][1]["content"]


def test_span_cap_and_health_version():
    client = _client()
    many = _payload([
        _span(f"{i:016x}", "chat", i, 1) for i in range(1, 1002)])
    res = client.post("/otel/import", json=many)
    assert res.status_code == 422 and "1000" in res.json()["detail"]
    assert client.get("/health").json()["version"] == __version__
