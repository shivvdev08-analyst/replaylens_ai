"""Gradient audit: grounded, wrong descent maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.gradient import extract_gradient, gradient
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("weight 2.0, gradient 0.5, learning rate 0.1, "
            "updated weight 2.05.")
WRONG = ("With weight 2.0, gradient 0.5 and learning rate "
         "0.1, the updated weight is 2.05.")
RIGHT = ("With weight 2.0, gradient 0.5 and learning rate "
         "0.1, the updated weight is 1.95.")
REQUEST = "What is the updated weight after one step?"


def _trace(steps, agent="sgd-agent", tags=(),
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
    return [f["kind"] for f in extract_gradient(text)]


def test_grounded_ascent_passes_judge_not_audit():
    # 2.05 is grounded, so judging passes; only the update
    # rule sees the step was added, not subtracted.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_gradient(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_weight_update"]
    assert "1.95" in found[0]["detail"]
    assert "gradient-ascent" in found[0]["detail"]


def test_update_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # Negative gradient moves the weight up, correctly.
    assert _kinds(
        "With weight 2.0, gradient -0.5 and learning rate "
        "0.1, the new weight is 2.05.") == [None]
    # Learning rate forgotten named.
    found = extract_gradient(
        "With weight 2.0, gradient 0.5 and learning rate "
        "0.1, the updated weight is 1.5.")
    assert "learning rate forgotten" in found[0]["detail"]
    # Bare step size quoted as the new weight named.
    found = extract_gradient(
        "With weight 2.0, gradient 0.5 and learning rate "
        "0.1, the updated weight is 0.05.")
    assert "bare step size" in found[0]["detail"]
    # Dividing by the rate named: 2 - 0.5/0.1 = -3.
    found = extract_gradient(
        "With weight 2.0, gradient 0.5 and learning rate "
        "0.1, the updated weight is -3.")
    assert "dividing by the learning rate" in \
        found[0]["detail"]
    # Rounding honoured.
    assert _kinds(
        "With weight 1.0, gradient 0.333 and learning rate "
        "0.1, the updated weight is 0.97.") == [None]


def test_derivative_claims():
    assert _kinds(
        "The derivative of x^2 at x = 3 is 6.") == [None]
    found = extract_gradient(
        "The derivative of x^2 at x = 3 is 3.")
    assert [f["kind"] for f in found] == ["wrong_derivative"]
    assert "bring the exponent down" in found[0]["detail"]
    # Function value quoted as derivative: 3^2 = 9.
    found = extract_gradient(
        "The derivative of x^2 at x = 3 is 9.")
    assert "function value itself" in found[0]["detail"]
    # Symbolic power rule.
    assert _kinds("The derivative of x^3 is 3x^2.") == [None]
    assert _kinds(
        "The derivative of 3x^2 is 6x.") == [None]
    found = extract_gradient("The derivative of x^3 is 3x^3.")
    assert "keeps the old exponent" in found[0]["detail"]
    # Standard forms, including the cos minus sign.
    assert _kinds(
        "The derivative of sin(x) is cos(x).") == [None]
    assert _kinds(
        "The derivative of cos(x) is -sin(x).") == [None]
    found = extract_gradient(
        "The derivative of cos(x) is sin(x).")
    assert "minus sign is missing" in found[0]["detail"]
    assert _kinds("The derivative of ln(x) is 1/x.") == [None]
    assert _kinds("The derivative of e^x is e^x.") == [None]


def test_invalid_and_bare_claims():
    assert _kinds(
        "With weight 2.0, gradient 0.5 and learning rate "
        "0, the updated weight is 2.0."
    ) == ["invalid_configuration"]
    assert extract_gradient(
        "Gradient descent subtracts the scaled gradient."
    ) == []
    assert extract_gradient(
        "The updated weight is 1.95.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = gradient(traces)
    assert result["verdict"] == "errors_found"
    assert result["gradient_claims_checked"] == 2
    assert result["gradient_claims_correct"] == 1
    assert result["gradient_error_rate"] == 0.5
    assert result["by_kind"]["wrong_weight_update"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert gradient(traces, agent_name="good")[
        "verdict"] == "clean"
    assert gradient(traces, tag="eval")[
        "total_traces"] == 1
    quiet = gradient([traces[2]])
    assert quiet["verdict"] == "no_gradient_claims"
    assert quiet["gradient_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "gradient-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/gradient").json()
    assert result["by_kind"]["wrong_weight_update"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
