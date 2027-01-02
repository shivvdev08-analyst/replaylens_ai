"""Gradient-clipping audit: grounded, wrong clip."""
from fastapi.testclient import TestClient

from app import __version__
from app.gradient_clipping import (
    extract_gradient_clipping, gradient_clipping)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("Gradient 6, gradient norm 10, max norm 1, "
            "clipped gradient is 1.0.")
WRONG = ("With gradient 6, gradient norm 10 and max "
         "norm 1, the clipped gradient is 1.0.")
RIGHT = ("With gradient 6, gradient norm 10 and max "
         "norm 1, the clipped gradient is 0.6.")
REQUEST = "What is the clipped gradient with max norm 1?"


def _trace(steps, agent="ml-agent", tags=(),
           input_text=REQUEST):
    trace = Trace(agent_name=agent, input=input_text,
                  tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type,
                    content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed,
                groundedness_score=0.9)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def _kinds(text):
    return [f["kind"]
            for f in extract_gradient_clipping(text)]


def test_grounded_value_passes_judge_not_audit():
    # 1.0 is grounded, so judging passes; only clipping
    # sees it is value clipping, not norm clipping.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_gradient_clipping(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_clipped_gradient"]
    assert "is 0.6, not 1" in found[0]["detail"]
    assert "VALUE clipping" in found[0]["detail"]
    assert _kinds(RIGHT) == [None]


def test_factor_and_clipped_norm_claims():
    assert _kinds(
        "With gradient norm 10 and max norm 1, the "
        "clipping factor is 0.1.") == [None]
    # Inverted ratio: 10 / 1.
    found = extract_gradient_clipping(
        "With gradient norm 10 and max norm 1, the "
        "clipping factor is 10.")
    assert [f["kind"] for f in found] == [
        "wrong_clipping_factor"]
    assert "inverted" in found[0]["detail"]
    # Below threshold: factor is 1, never scaled up.
    assert _kinds(
        "With gradient norm 0.5 and max norm 1, the "
        "clipping factor is 1.") == [None]
    found = extract_gradient_clipping(
        "With gradient norm 0.5 and max norm 1, the "
        "clipped norm is 1.0.")
    assert [f["kind"] for f in found] == [
        "wrong_clipped_norm"]
    assert "never scales" in found[0]["detail"]


def test_gradient_norm_from_components():
    assert _kinds(
        "With gradient components 3 and 4, the "
        "gradient norm is 5.") == [None]
    # L1 sum instead of L2 length.
    found = extract_gradient_clipping(
        "With gradient components 3 and 4, the "
        "gradient norm is 7.")
    assert [f["kind"] for f in found] == [
        "wrong_gradient_norm"]
    assert "L1" in found[0]["detail"]
    # A bare stated norm is an input, not a claim.
    assert extract_gradient_clipping(
        "The gradient norm is 10.") == []


def test_value_clipping_and_updated_weight():
    # Clip value stated: clamp is correct there.
    assert _kinds(
        "With gradient 6 and clip value 1, the "
        "clipped gradient is 1.") == [None]
    assert _kinds(
        "With gradient -6 and clip value 1, the "
        "clipped gradient is -1.") == [None]
    base = ("With weight 2, gradient 6, gradient norm "
            "10, max norm 1 and learning rate 0.5, with "
            "clipping the updated weight is ")
    assert _kinds(base + "1.7.") == [None]
    # Unclipped update: 2 - 0.5 * 6 = -1.
    found = extract_gradient_clipping(base + "-1.0.")
    assert [f["kind"] for f in found] == [
        "wrong_updated_weight"]
    assert "UNCLIPPED" in found[0]["detail"]
    # No clipping inputs stated: not checkable.
    assert extract_gradient_clipping(
        "The clipped gradient is 0.6.") == []


def test_invalid_configuration():
    assert _kinds(
        "With gradient norm 10 and max norm 0, the "
        "clipping factor is 0.") == [
        "invalid_configuration"]
    assert _kinds(
        "With gradient 6 and clip value -1, the "
        "clipped gradient is -1.") == [
        "invalid_configuration"]


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = gradient_clipping(traces)
    assert result["verdict"] == "errors_found"
    assert result["gradient_clipping_claims_checked"] == 2
    assert result["gradient_clipping_claims_correct"] == 1
    assert result["gradient_clipping_error_rate"] == 0.5
    assert result["by_kind"]["wrong_clipped_gradient"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert gradient_clipping(traces, agent_name="good")[
        "verdict"] == "clean"
    assert gradient_clipping(traces, tag="eval")[
        "total_traces"] == 1
    quiet = gradient_clipping([traces[2]])
    assert quiet["verdict"] == "no_gradient_clipping_claims"
    assert quiet["gradient_clipping_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "clip-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get(
        "/metrics/gradient-clipping").json()
    assert result["by_kind"][
        "wrong_clipped_gradient"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
