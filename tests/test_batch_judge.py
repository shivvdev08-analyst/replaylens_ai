"""Batch judging (v1.14.0): POST /traces/judge-all drains the unjudged
backlog oldest first, skips judged/no-output traces, honours the limit."""
from fastapi.testclient import TestClient

from app import __version__
from app.batch_judge import needs_judging
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]
GROUNDED = "Customers can request a full refund within 30 days of purchase."
INVENTED = "Customers can request a full refund within 90 days of purchase."


def _client():
    return TestClient(create_app(seed=False))


def _add(client, agent, content=None):
    trace = client.post("/traces", json={
        "agent_name": agent, "input": "What is the refund policy?"}).json()
    if content is not None:
        client.post(f"/traces/{trace['id']}/steps", json={
            "type": "output", "content": content,
            "evidence_chunks": EVIDENCE})
    return trace["id"]


def test_judge_all_judges_unjudged_and_reports_summary():
    client = _client()
    good = _add(client, "agent-a", GROUNDED)
    bad = _add(client, "agent-a", INVENTED)
    _add(client, "agent-a")  # no output steps: nothing to judge
    out = client.post("/traces/judge-all", json={}).json()
    assert out["judge"] == "rule-based-v6"
    assert out["considered"] == 3
    assert out["judged"] == 2
    assert out["passed"] == 1 and out["flagged"] == 1
    assert out["flagged_claims"] == 1
    assert out["skipped_no_output_steps"] == 1
    assert out["skipped_already_judged"] == 0
    assert out["remaining_unjudged"] == 0
    # Oldest first: the grounded trace was recorded before the bad one.
    assert [r["trace_id"] for r in out["results"]] == [good, bad]
    assert client.get(f"/traces/{bad}").json()["status"] == "flagged"


def test_second_call_skips_already_judged_unless_forced():
    client = _client()
    _add(client, "agent-a", GROUNDED)
    assert client.post("/traces/judge-all", json={}).json()["judged"] == 1
    out = client.post("/traces/judge-all", json={}).json()
    assert out["judged"] == 0 and out["skipped_already_judged"] == 1
    # Re-judging after a judge upgrade is explicit, never the default.
    forced = client.post(
        "/traces/judge-all", json={"only_unjudged": False}).json()
    assert forced["judged"] == 1 and forced["skipped_already_judged"] == 0


def test_limit_and_agent_filter_bound_the_batch():
    client = _client()
    for _ in range(3):
        _add(client, "agent-a", GROUNDED)
    _add(client, "agent-b", GROUNDED)
    out = client.post("/traces/judge-all", json={
        "agent_name": "AGENT-A", "limit": 2}).json()
    assert out["considered"] == 3 and out["judged"] == 2
    assert out["remaining_unjudged"] == 1  # agent-b is outside the filter
    out = client.post("/traces/judge-all", json={}).json()
    assert out["judged"] == 2 and out["remaining_unjudged"] == 0
    assert client.post(
        "/traces/judge-all", json={"limit": 0}).status_code == 422
    assert client.post(
        "/traces/judge-all", json={"limit": 201}).status_code == 422


def test_no_body_uses_defaults_and_health_version():
    client = _client()
    _add(client, "agent-a", GROUNDED)
    out = client.post("/traces/judge-all").json()
    assert out["only_unjudged"] is True and out["limit"] == 50
    assert out["judged"] == 1
    assert client.get("/health").json()["version"] == __version__


def test_needs_judging_ignores_non_output_steps():
    prompt = Step(trace_id="t", type=StepType.prompt, content="hi")
    prompt.judge_result = JudgeResult(step_id=prompt.id, passed=None)
    output = Step(trace_id="t", type=StepType.output, content="answer")
    output.judge_result = JudgeResult(step_id=output.id, passed=True)
    trace = Trace(agent_name="a", input="q", steps=[prompt, output])
    assert needs_judging(trace) is False
    output.judge_result = None
    assert needs_judging(trace) is True
    assert needs_judging(Trace(agent_name="a", input="q")) is False
