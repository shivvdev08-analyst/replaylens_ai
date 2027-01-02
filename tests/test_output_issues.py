"""Degenerate-output audit (v1.44.0): useless answers with no false claim."""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.output_issues import output_issues

EVIDENCE = ["Customers can request a refund within 30 days of purchase."]


def _trace(agent="rag-agent", content="Refunds are available within 30 days.",
           chunks=EVIDENCE, tags=(), judge_passed=None, step_type=StepType.output):
    trace = Trace(agent_name=agent, input="refund window?", tags=list(tags))
    step = Step(trace_id=trace.id, type=step_type, content=content,
                evidence_chunks=list(chunks))
    if judge_passed is not None:
        step.judge_result = JudgeResult(step_id=step.id, passed=judge_passed,
                                        groundedness_score=1.0)
    trace.steps = [step]
    return trace


def test_refusal_with_evidence_that_passed_judging():
    result = output_issues([_trace(
        content="I don't know the refund window.", judge_passed=True)])
    assert result["verdict"] == "issues_found"
    assert result["steps_checked"] == 1
    assert result["issue_rate"] == 1.0
    assert result["by_kind"]["refusal"] == 1
    worst = result["worst_steps"][0]
    # Passed judging + evidence attached: the suspicious combination.
    assert worst["judge_passed"] is True
    assert worst["evidence_chunks"] == 1
    assert "don't know" in worst["examples"][0]["detail"]


def test_grounded_answer_is_clean():
    result = output_issues([_trace()])
    assert result["verdict"] == "clean"
    assert result["issue_rate"] == 0.0
    assert result["total_issues"] == 0
    assert result["worst_steps"] == []


def test_empty_and_literal_outputs():
    result = output_issues([
        _trace(content="   "),
        _trace(content="null"),
        _trace(content="..."),
    ])
    assert result["by_kind"]["empty_output"] == 3
    assert result["steps_with_issues"] == 3


def test_placeholder_leaks_but_not_redaction_markers():
    result = output_issues([
        _trace(content="Hello {{customer_name}}, refund due [insert date]. TODO"),
        _trace(content="We emailed [redacted:email] about the 30-day window."),
    ])
    assert result["by_kind"]["placeholder_leak"] == 3
    assert result["steps_with_issues"] == 1
    details = " ".join(e["detail"]
                        for e in result["worst_steps"][0]["examples"])
    assert "{{customer_name}}" in details
    assert "[insert date]" in details


def test_error_leak():
    result = output_issues([_trace(
        content="Traceback (most recent call last): ValueError: bad chunk")])
    assert result["by_kind"]["error_leak"] == 2


def test_repeated_sentence_loop_and_threshold():
    sentence = "Your refund is being processed right now. "
    result = output_issues([_trace(content=sentence * 3)])
    assert result["by_kind"]["repeated_sentence"] == 1
    assert "repeated 3 times" in result["worst_steps"][0]["examples"][0]["detail"]
    # Two repeats stay under the default threshold of three.
    assert output_issues([_trace(content=sentence * 2)])["total_issues"] == 0
    # Short repeats are not a loop.
    assert output_issues([_trace(content="Yes. Yes. Yes. Yes.")])[
        "total_issues"] == 0


def test_only_output_steps_scanned_and_no_outputs_is_null_rate():
    prompt_only = _trace(content="TODO: I don't know {{x}}",
                         step_type=StepType.prompt)
    result = output_issues([prompt_only])
    assert result["verdict"] == "no_output_steps"
    assert result["steps_checked"] == 0
    assert result["issue_rate"] is None
    # Agent with nothing checked sorts last, never cleanest.
    assert result["by_agent"][0]["issue_rate"] is None


def test_filters_and_per_agent_order():
    traces = [
        _trace(agent="bad-agent", content="As an AI, I cannot help with that."),
        _trace(agent="good-agent"),
        _trace(agent="bad-agent", tags=["prod"]),
    ]
    result = output_issues(traces)
    assert result["by_agent"][0]["agent_name"] == "bad-agent"
    assert result["by_agent"][0]["issue_rate"] == 0.5
    assert output_issues(traces, agent_name="GOOD")["steps_checked"] == 1
    tagged = output_issues(traces, tag="prod")
    assert tagged["steps_checked"] == 1
    assert tagged["verdict"] == "clean"


def test_endpoint_and_version():
    client = TestClient(create_app(seed=False))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "refund window?"}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output",
        "content": "Hello {{customer_name}}, customers can request a "
                   "refund within 30 days of purchase.",
        "evidence_chunks": EVIDENCE})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/output-issues").json()
    assert body["verdict"] == "issues_found"
    assert body["by_kind"]["placeholder_leak"] == 1
    # Grounded wording carries the placeholder past the judge -- the point.
    assert body["worst_steps"][0]["judge_passed"] is True
    assert client.get("/metrics/output-issues",
                      params={"min_sentence_repeats": 1}).status_code == 422
