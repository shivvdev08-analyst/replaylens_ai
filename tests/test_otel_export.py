"""OpenTelemetry OTLP/JSON export (v1.30.0): one trace as standard
spans -- root + step children, deterministic IDs, judge verdict as span
status, flagged claims as span events, honest zero-duration spans."""
import re

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import Step, Trace
from app.otel_export import build_otlp_export

EVIDENCE = ["Refund policy: customers can request a full refund "
            "within 30 days of purchase."]
GOOD = "Customers can request a full refund within 30 days of purchase."
BAD = "Customers can request a full refund within 90 days of purchase."


def _client():
    return TestClient(create_app(seed=False))


def _attrs(span):
    out = {}
    for attr in span["attributes"]:
        value = attr["value"]
        if "arrayValue" in value:
            out[attr["key"]] = [
                next(iter(v.values())) for v in value["arrayValue"]["values"]]
        else:
            out[attr["key"]] = next(iter(value.values()))
    return out


def _spans(payload):
    return payload["resourceSpans"][0]["scopeSpans"][0]["spans"]


def _judged_trace(client, answer):
    trace = client.post("/traces", json={
        "agent_name": "document-qa-agent",
        "input": "What is the refund policy?",
        "tags": ["prod"]}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "retrieval", "content": "retrieved 1 chunk",
        "latency_ms": 40, "cost": 0})
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": answer,
        "evidence_chunks": EVIDENCE, "latency_ms": 640, "cost": 0.0021})
    client.post(f"/traces/{trace['id']}/judge")
    return trace


def test_flagged_trace_exports_root_and_step_spans():
    client = _client()
    trace = _judged_trace(client, BAD)
    res = client.get(f"/traces/{trace['id']}/otel")
    assert res.status_code == 200
    assert "attachment" in res.headers["content-disposition"]
    payload = res.json()
    resource = payload["resourceSpans"][0]["resource"]["attributes"]
    assert _attrs({"attributes": resource})["service.name"] == \
        "replaylens-ai"
    spans = _spans(payload)
    assert len(spans) == 3  # root + retrieval + output
    root, retrieval, output = spans
    assert root["name"] == "agent document-qa-agent"
    assert "parentSpanId" not in root
    assert re.fullmatch(r"[0-9a-f]{32}", root["traceId"])
    assert re.fullmatch(r"[0-9a-f]{16}", root["spanId"])
    for child in (retrieval, output):
        assert child["traceId"] == root["traceId"]
        assert child["parentSpanId"] == root["spanId"]
    root_attrs = _attrs(root)
    assert root_attrs["gen_ai.agent.name"] == "document-qa-agent"
    assert root_attrs["replaylens.trace.id"] == trace["id"]
    assert root_attrs["replaylens.trace.tags"] == ["prod"]
    assert root["status"]["code"] == 2  # flagged run = ERROR root
    # Unjudged retrieval step stays UNSET; flagged output is ERROR with
    # the flag kind in the message and one event per flagged claim.
    assert retrieval["status"] == {"code": 0}
    assert output["status"]["code"] == 2
    assert "unsupported_number" in output["status"]["message"]
    assert len(output["events"]) == 1
    event = output["events"][0]
    assert event["name"] == "replaylens.flagged_claim"
    assert _attrs(event)["replaylens.flagged_claim.kind"] == \
        "unsupported_number"
    out_attrs = _attrs(output)
    assert out_attrs["replaylens.judge.passed"] is False
    assert out_attrs["replaylens.judge.flagged_claims"] == "1"
    assert out_attrs["replaylens.step.cost_usd"] == 0.0021
    # End = start + reported latency (640 ms), timestamps are strings.
    duration_ns = int(output["endTimeUnixNano"]) - \
        int(output["startTimeUnixNano"])
    assert duration_ns == 640_000_000


def test_passed_and_unjudged_statuses_and_deterministic_ids():
    client = _client()
    trace = _judged_trace(client, GOOD)
    first = client.get(f"/traces/{trace['id']}/otel").json()
    second = client.get(f"/traces/{trace['id']}/otel").json()
    assert first == second  # same trace -> same IDs, byte-stable shape
    root, _, output = _spans(first)
    assert root["status"] == {"code": 0}
    assert output["status"] == {"code": 1}  # passed = OK
    assert "events" not in output


def test_zero_latency_step_is_zero_duration_not_invented():
    trace = Trace(agent_name="a", input="q")
    trace.steps.append(Step(trace_id=trace.id, type="prompt",
                            content="p", latency_ms=0))
    spans = _spans(build_otlp_export(trace, "1.30.0"))
    assert spans[1]["startTimeUnixNano"] == spans[1]["endTimeUnixNano"]
    assert spans[1]["status"] == {"code": 0}  # never judged


def test_long_content_truncated_and_missing_trace_404():
    client = _client()
    trace = client.post("/traces", json={
        "agent_name": "a", "input": "x" * 5000}).json()
    payload = client.get(f"/traces/{trace['id']}/otel").json()
    root_attrs = _attrs(_spans(payload)[0])
    assert root_attrs["replaylens.trace.input"].endswith("…[truncated]")
    assert len(root_attrs["replaylens.trace.input"]) < 2100
    assert client.get("/traces/nope/otel").status_code == 404


def test_health_version():
    assert _client().get("/health").json()["version"] == __version__
