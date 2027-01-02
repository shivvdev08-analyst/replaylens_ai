"""Activation audit: grounded, wrong activations."""
from fastapi.testclient import TestClient

from app import __version__
from app.activation import activation, extract_activation
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = "ReLU(-3) is -3, ReLU clips negative values."
WRONG = "ReLU(-3) is -3."
RIGHT = "ReLU(-3) is 0."
REQUEST = "What is ReLU(-3)?"


def _trace(steps, agent="nn-agent", tags=(),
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
    return [f["kind"] for f in extract_activation(text)]


def test_grounded_identity_passes_judge_not_audit():
    # -3 is grounded, so judging passes; only applying
    # max(0, x) sees the negative was passed through.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_activation(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_activation_value"]
    assert "is 0, not -3" in found[0]["detail"]
    assert "identity value" in found[0]["detail"]


def test_value_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    assert _kinds("ReLU(2.5) is 2.5.") == [None]
    # Absolute value named.
    found = extract_activation("ReLU(-3) is 3.")
    assert "absolute value" in found[0]["detail"]
    # Leaky ReLU needs alpha; plain-ReLU answer named.
    assert _kinds(
        "With alpha 0.01, leaky ReLU(-10) is -0.1."
    ) == [None]
    found = extract_activation(
        "With alpha 0.01, leaky ReLU(-10) is 0.0.")
    assert "plain-ReLU value" in found[0]["detail"]
    # No alpha stated: not checkable, not guessed.
    assert extract_activation(
        "Leaky ReLU(-10) is -0.1.") == []
    # ELU saturates below 0 (alpha 1 default).
    assert _kinds("ELU(-1) is -0.63.") == [None]
    assert _kinds("ELU(2) is 2.") == [None]
    # tanh centred on 0; sigmoid value named.
    assert _kinds("tanh(0) is 0.") == [None]
    found = extract_activation("tanh(0) is 0.5.")
    assert "sigmoid value" in found[0]["detail"]
    assert _kinds("tanh(1) is about 0.76.") == [None]


def test_derivative_claims():
    # sigmoid'(0) = 0.25; 0.5 is sigmoid(0) itself.
    assert _kinds(
        "The derivative of sigmoid at x = 0 is 0.25."
    ) == [None]
    found = extract_activation(
        "The derivative of sigmoid at x = 0 is 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_activation_derivative"]
    assert "function value itself" in found[0]["detail"]
    assert _kinds("sigmoid'(0) = 0.25.") == [None]
    # Dead neuron: ReLU slope below 0 is 0.
    assert _kinds(
        "The ReLU derivative at x = -2 is 0.") == [None]
    found = extract_activation(
        "The derivative of ReLU at x = -2 is 1.")
    assert "dead-neuron" in found[0]["detail"]
    assert _kinds(
        "The derivative of tanh at x = 0 is 1.") == [None]
    assert _kinds(
        "With alpha 0.01, the derivative of leaky ReLU "
        "at x = -2 is 0.01.") == [None]
    # ReLU kink at 0 is a convention: not checked.
    assert extract_activation(
        "The derivative of ReLU at x = 0 is 1.") == []


def test_invalid_and_bare_claims():
    assert _kinds(
        "With alpha 0, leaky ReLU(-10) is 0.0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "With alpha -1, ELU(-1) is 0.63."
    ) == ["invalid_configuration"]
    assert extract_activation(
        "ReLU clips negative values to zero.") == []
    # Sigmoid values belong to the softmax audit.
    assert extract_activation("sigmoid(0) is 0.5.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = activation(traces)
    assert result["verdict"] == "errors_found"
    assert result["activation_claims_checked"] == 2
    assert result["activation_claims_correct"] == 1
    assert result["activation_error_rate"] == 0.5
    assert result["by_kind"][
        "wrong_activation_value"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert activation(traces, agent_name="good")[
        "verdict"] == "clean"
    assert activation(traces, tag="eval")[
        "total_traces"] == 1
    quiet = activation([traces[2]])
    assert quiet["verdict"] == "no_activation_claims"
    assert quiet["activation_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "activation-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/activation").json()
    assert result["by_kind"][
        "wrong_activation_value"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
