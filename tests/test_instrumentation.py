"""Instrumentation coverage (v1.36.0): recording completeness audit."""
from fastapi.testclient import TestClient

from app import __version__
from app.instrumentation import instrumentation_coverage
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace


def _trace(agent="qa-agent", tags=None, prompt=True, output=True,
           evidence=True, judged=True, latency=10, cost=0.001):
    trace = Trace(agent_name=agent, input="Refund policy?",
                  tags=tags or [])
    steps = []
    if prompt:
        steps.append(Step(trace_id=trace.id, type=StepType.prompt,
                          content="Refund policy?", latency_ms=latency,
                          cost=cost))
    if output:
        step = Step(trace_id=trace.id, type=StepType.output,
                    content="Refund within 30 days.",
                    evidence_chunks=(["Refunds within 30 days."]
                                     if evidence else []),
                    latency_ms=latency, cost=cost)
        if judged:
            step.judge_result = JudgeResult(
                step_id=step.id, groundedness_score=0.9, passed=True)
        steps.append(step)
    trace.steps = steps
    return trace


def _checks(result):
    return {c["key"]: c for c in result["checks"]}


def test_complete_recording_verdict():
    result = instrumentation_coverage([_trace(tags=["prod"])])
    assert result["verdict"] == "complete"
    assert all(c["rate"] == 1.0 for c in result["checks"])


def test_zero_latency_cost_do_not_drive_verdict():
    # A deterministic local agent legitimately reports $0.
    result = instrumentation_coverage([_trace(latency=0, cost=0)])
    assert result["verdict"] == "complete"
    checks = _checks(result)
    assert checks["steps_with_cost_reported"]["rate"] == 0.0
    assert checks["steps_with_cost_reported"]["core"] is False


def test_gaps_named_with_example_traces():
    bare = _trace(agent="bare-agent", prompt=False, evidence=False,
                  judged=False)
    no_output = _trace(agent="bare-agent", output=False)
    result = instrumentation_coverage([_trace(), bare, no_output])
    assert result["verdict"] == "gaps_found"
    checks = _checks(result)
    assert checks["traces_with_output"]["covered"] == 2
    assert checks["output_steps_with_evidence"]["rate"] == 0.5
    assert checks["output_steps_judged"]["rate"] == 0.5
    gaps = result["gaps"]
    assert [g["trace_id"] for g in gaps["traces_without_output"]] == [
        no_output.id]
    assert [g["trace_id"]
            for g in gaps["traces_with_unevidenced_output"]] == [bare.id]
    assert [g["trace_id"]
            for g in gaps["traces_with_unjudged_output"]] == [bare.id]


def test_no_traces_is_not_full_coverage():
    result = instrumentation_coverage([])
    assert result["verdict"] == "no_traces"
    assert all(c["rate"] is None for c in result["checks"])
    assert result["agents"] == []


def test_agent_breakdown_worst_evidence_first_and_filters():
    traces = [_trace(agent="good", tags=["prod"]),
              _trace(agent="bad", evidence=False, judged=False),
              _trace(agent="no-output", output=False)]
    result = instrumentation_coverage(traces)
    assert [a["agent_name"] for a in result["agents"]] == [
        "bad", "good", "no-output"]
    assert result["agents"][0]["output_evidence_rate"] == 0.0
    assert result["agents"][2]["output_evidence_rate"] is None
    filtered = instrumentation_coverage(traces, tag="prod")
    assert filtered["traces"] == 1 and filtered["verdict"] == "complete"
    by_agent = instrumentation_coverage(traces, agent_name="BAD")
    assert by_agent["traces"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app(seed=False))
    empty = client.get("/metrics/instrumentation").json()
    assert empty["verdict"] == "no_traces"
    created = client.post("/traces", json={
        "agent_name": "qa-agent", "input": "Refund policy?"}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": "Refund within 30 days."})
    body = client.get("/metrics/instrumentation").json()
    assert body["verdict"] == "gaps_found"
    assert body["gaps"]["traces_with_unevidenced_output"][0][
        "trace_id"] == created["id"]
    assert client.get("/metrics/instrumentation?limit=0").status_code == 422
    assert client.get("/health").json()["version"] == __version__
