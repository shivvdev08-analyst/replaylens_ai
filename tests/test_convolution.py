"""Convolution audit: grounded, wrong layer maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.convolution import convolution, extract_convolution
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("input 32x32, kernel 3x3, stride 1, padding 1, "
            "output size 30x30.")
WRONG = ("With input 32x32, kernel 3x3, stride 1 and "
         "padding 1, the output size is 30x30.")
RIGHT = ("With input 32x32, kernel 3x3, stride 1 and "
         "padding 1, the output size is 32x32.")
REQUEST = "What is the convolution output size?"


def _trace(steps, agent="cnn-agent", tags=(),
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
    return [f["kind"] for f in extract_convolution(text)]


def test_grounded_wrong_output_size_passes_judge_not_audit():
    # 30x30 is grounded, so judging passes; only the
    # formula sees the forgotten padding.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_convolution(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_output_size"]
    assert "32x32" in found[0]["detail"]
    assert "padding forgotten" in found[0]["detail"]


def test_output_size_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # Stride 2 halves a same-padded 32x32.
    assert _kinds(
        "With input 32x32, kernel 3x3, stride 2 and "
        "padding 1, the output size is 16x16.") == [None]
    # Pooling defaults stride to the pool size.
    assert _kinds(
        "Max pooling with input 32x32 and pool size 2x2 "
        "gives output size 16x16.") == [None]
    # Same padding preserves size at stride 1.
    assert _kinds(
        "With input 32x32, kernel 3x3, same padding and "
        "stride 1, the output size is 32x32.") == [None]
    # Missing +1 named.
    found = extract_convolution(
        "With input 32x32, kernel 3x3, stride 1 and "
        "padding 0, the output size is 29x29.")
    assert "without the +1" in found[0]["detail"]
    # Rounded up instead of floored named.
    found = extract_convolution(
        "With input 8x8, kernel 3x3, stride 2 and "
        "padding 0, the output size is 4x4.")
    assert "rounded up" in found[0]["detail"]
    # Stride ignored named.
    found = extract_convolution(
        "With input 32x32, kernel 3x3, stride 2 and "
        "padding 1, the output size is 32x32.")
    assert "stride ignored" in found[0]["detail"]


def test_parameter_counts():
    base = ("A conv layer with 3 input channels, 64 "
            "output channels and a 3x3 kernel ")
    assert _kinds(base + "has 1,792 parameters.") == [None]
    found = extract_convolution(
        base + "has 1,728 parameters.")
    assert [f["kind"] for f in found] == [
        "wrong_parameter_count"]
    assert "1,792" in found[0]["detail"]
    assert "without bias" in found[0]["detail"]
    # No-bias is correct when stated.
    assert _kinds(
        base + "without bias has 1,728 parameters."
    ) == [None]
    # Forgetting input channels named: (3*3+1)*64 = 640.
    found = extract_convolution(
        base + "has 640 parameters.")
    assert "input channels" in found[0]["detail"]
    # Linear layer: (128+1)*10, not 128*10.
    assert _kinds(
        "A linear layer with 128 input features and 10 "
        "output features has 1,290 parameters.") == [None]
    found = extract_convolution(
        "A linear layer with 128 inputs and 10 outputs "
        "has 1,280 parameters.")
    assert "without bias" in found[0]["detail"]


def test_invalid_and_bare_claims():
    assert _kinds(
        "With input 4x4, kernel 5x5, stride 1 and "
        "padding 0, the output size is 1x1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "With input 32x32, kernel 3x3, stride 0, the "
        "output size is 32x32."
    ) == ["invalid_configuration"]
    assert extract_convolution(
        "Convolutions slide a kernel over the input."
    ) == []
    assert extract_convolution(
        "The output size is 32x32.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = convolution(traces)
    assert result["verdict"] == "errors_found"
    assert result["convolution_claims_checked"] == 2
    assert result["convolution_claims_correct"] == 1
    assert result["convolution_error_rate"] == 0.5
    assert result["by_kind"]["wrong_output_size"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert convolution(traces, agent_name="good")[
        "verdict"] == "clean"
    assert convolution(traces, tag="eval")[
        "total_traces"] == 1
    quiet = convolution([traces[2]])
    assert quiet["verdict"] == "no_convolution_claims"
    assert quiet["convolution_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "convolution-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/convolution").json()
    assert result["by_kind"]["wrong_output_size"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
