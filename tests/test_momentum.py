"""Momentum audit: grounded, wrong momentum maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.momentum import extract_momentum, momentum

EVIDENCE = ("Gradient 2, momentum 0.9, velocity is 1.8.")
WRONG = ("With gradient 2 and momentum 0.9, "
         "the velocity is 1.8.")
RIGHT = ("With gradient 2 and momentum 0.9, "
         "the velocity is 2.")
REQUEST = "What is the momentum velocity?"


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
    return [f["kind"] for f in extract_momentum(text)]


def test_grounded_value_passes_judge_not_audit():
    # 1.8 is grounded, so judging passes; only recomputing
    # the velocity sees mu hit the gradient, not v_prev.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_momentum(WRONG)
    assert [f["kind"] for f in found] == ["wrong_velocity"]
    assert "is 2, not 1.8" in found[0]["detail"]
    assert "weights swapped" in found[0]["detail"]


def test_velocity_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # With history: v = 0.9 * 10 + 2 = 11.
    assert _kinds(
        "With gradient 2, momentum 0.9 and previous "
        "velocity 10, the velocity is 11.") == [None]
    # EMA form borrowed from Adam: 0.9*10 + 0.1*2 = 9.2.
    found = extract_momentum(
        "With gradient 2, momentum 0.9 and previous "
        "velocity 10, the velocity is 9.2.")
    assert [f["kind"] for f in found] == ["wrong_velocity"]
    assert "not an average" in found[0]["detail"]
    # mu dropped: 10 + 2 = 12, named.
    found = extract_momentum(
        "With gradient 2, momentum 0.9 and previous "
        "velocity 10, the velocity is 12.")
    assert "mu dropped" in found[0]["detail"]
    # No inputs stated: not checkable, not guessed.
    assert extract_momentum("The velocity is 11.") == []


def test_steady_state_velocity_claims():
    # Constant g = 2 at mu = 0.9 settles at 2 / 0.1 = 20.
    assert _kinds(
        "With gradient 2 and momentum 0.9, the "
        "steady-state velocity is 20.") == [None]
    # EMA steady state is just g itself, named.
    found = extract_momentum(
        "With gradient 2 and momentum 0.9, the "
        "steady-state velocity is 2.")
    assert [f["kind"] for f in found] == [
        "wrong_steady_state_velocity"]
    assert "AMPLIFIES" in found[0]["detail"]
    # g * mu = 1.8, named.
    found = extract_momentum(
        "With gradient 2 and momentum 0.9, the "
        "steady-state velocity is 1.8.")
    assert "scaling the gradient down" in found[0]["detail"]


def test_update_claims():
    # lr * v = 0.1 * 11 = 1.1, velocity stated directly.
    assert _kinds(
        "With learning rate 0.1 and velocity 11, "
        "the momentum update is 1.1.") == [None]
    # Velocity through its parts: v = 0.9*10 + 2 = 11.
    assert _kinds(
        "With learning rate 0.1, gradient 2, momentum "
        "0.9 and previous velocity 10, the momentum "
        "update is 1.1.") == [None]
    # Plain SGD ignores the velocity: 0.1 * 2 = 0.2.
    found = extract_momentum(
        "With learning rate 0.1, gradient 2, momentum "
        "0.9 and previous velocity 10, the momentum "
        "update is 0.2.")
    assert [f["kind"] for f in found] == [
        "wrong_momentum_update"]
    assert "plain SGD" in found[0]["detail"]


def test_updated_weight_claims():
    # w' = 5 - 1.1 = 3.9: momentum subtracts the step.
    assert _kinds(
        "With current weight 5, learning rate 0.1 and "
        "velocity 11, the updated weight is 3.9.") == [None]
    # Adding the step is gradient ascent, named.
    found = extract_momentum(
        "With current weight 5, learning rate 0.1 and "
        "velocity 11, the updated weight is 6.1.")
    assert [f["kind"] for f in found] == [
        "wrong_updated_weight"]
    assert "ASCENT" in found[0]["detail"]


def test_invalid_configuration():
    # mu = 1 never forgets; steady state divides by zero.
    assert _kinds(
        "With gradient 2 and momentum 1, the velocity "
        "is 2.") == ["invalid_configuration"]
    # Negative mu flips the past velocity every step.
    assert _kinds(
        "With gradient 2 and momentum -0.9, the "
        "velocity is 2.") == ["invalid_configuration"]
    # Non-positive learning rate.
    assert _kinds(
        "With learning rate 0 and velocity 11, the "
        "momentum update is 0.") == ["invalid_configuration"]


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = momentum(traces)
    assert result["verdict"] == "errors_found"
    assert result["momentum_claims_checked"] == 2
    assert result["momentum_claims_correct"] == 1
    assert result["momentum_error_rate"] == 0.5
    assert result["by_kind"]["wrong_velocity"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert momentum(traces, agent_name="good")[
        "verdict"] == "clean"
    assert momentum(traces, tag="eval")[
        "total_traces"] == 1
    quiet = momentum([traces[2]])
    assert quiet["verdict"] == "no_momentum_claims"
    assert quiet["momentum_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "momentum-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/momentum").json()
    assert result["by_kind"]["wrong_velocity"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
