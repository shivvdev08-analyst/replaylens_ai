"""Adam audit: grounded, wrong Adam maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.adam import adam, extract_adam
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("Gradient 2, beta1 0.9, first moment is 1.8.")
WRONG = ("With gradient 2 and beta1 0.9, "
         "the first moment is 1.8.")
RIGHT = ("With gradient 2 and beta1 0.9, "
         "the first moment is 0.2.")
REQUEST = "What is the first moment?"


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
    return [f["kind"] for f in extract_adam(text)]


def test_grounded_value_passes_judge_not_audit():
    # 1.8 is grounded, so judging passes; only recomputing
    # the moving average sees beta1 hit the gradient
    # instead of the (zero) previous moment.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_adam(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_first_moment"]
    assert "is 0.2, not 1.8" in found[0]["detail"]
    assert "weights are swapped" in found[0]["detail"]


def test_first_moment_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # Previous moment stated: 0.9 * 1 + 0.1 * 2 = 1.1.
    assert _kinds(
        "With gradient 2, beta1 0.9 and previous "
        "moment 1, the first moment is 1.1.") == [None]
    # Bare gradient named.
    found = extract_adam(
        "With gradient 2 and beta1 0.9, "
        "the first moment is 2.0.")
    assert "bare gradient" in found[0]["detail"]
    # No inputs stated: not checkable, not guessed.
    assert extract_adam("The first moment is 0.2.") == []


def test_second_moment_claims():
    # (1 - 0.999) * 2^2 = 0.004 from a zero start.
    assert _kinds(
        "With gradient 2 and beta2 0.999, "
        "the second moment is 0.004.") == [None]
    # Unsquared gradient: 0.5 * 2 = 1 instead of
    # 0.5 * 4 = 2, named.
    found = extract_adam(
        "With gradient 2 and beta2 0.5, "
        "the second moment is 1.")
    assert [f["kind"] for f in found] == [
        "wrong_second_moment"]
    assert "never squared" in found[0]["detail"]


def test_bias_correction_claims():
    # m_hat = 0.2 / (1 - 0.9) = 2 at step 1: the
    # correction recovers the gradient itself.
    assert _kinds(
        "With m 0.2, beta1 0.9 and step 1, the "
        "bias-corrected first moment is 2.") == [None]
    # Multiplying by the factor instead of dividing.
    found = extract_adam(
        "With m 0.2, beta1 0.9 and step 1, the "
        "bias-corrected first moment is 0.02.")
    assert [f["kind"] for f in found] == [
        "wrong_bias_correction"]
    assert "MULTIPLIED" in found[0]["detail"]
    # v_hat form: 0.004 / (1 - 0.999) = 4.
    assert _kinds(
        "With v 0.004, beta2 0.999 and step 1, "
        "v_hat is 4.") == [None]


def test_update_claims():
    # 0.1 * 0.5 / sqrt(0.25) = 0.1.
    assert _kinds(
        "With learning rate 0.1, m_hat 0.5 and "
        "v_hat 0.25, the Adam update is 0.1.") == [None]
    # Square root dropped: 0.1 * 0.5 / 0.25 = 0.2, named.
    found = extract_adam(
        "With learning rate 0.1, m_hat 0.5 and "
        "v_hat 0.25, the Adam update is 0.2.")
    assert [f["kind"] for f in found] == [
        "wrong_adam_update"]
    assert "square root dropped" in found[0]["detail"]
    # eps guarding a zero v_hat: 0.1 * 0.5 / 0.001 = 50.
    assert _kinds(
        "With learning rate 0.1, m_hat 0.5, v_hat 0 "
        "and eps 0.001, the Adam update is 50.") == [None]


def test_updated_weight_claims():
    # w' = 2 - 0.1 = 1.9: Adam subtracts the step.
    assert _kinds(
        "With current weight 2, learning rate 0.1, "
        "m_hat 0.5 and v_hat 0.25, the updated "
        "weight is 1.9.") == [None]
    # Adding the step is gradient ascent, named.
    found = extract_adam(
        "With current weight 2, learning rate 0.1, "
        "m_hat 0.5 and v_hat 0.25, the updated "
        "weight is 2.1.")
    assert [f["kind"] for f in found] == [
        "wrong_updated_weight"]
    assert "ASCENT" in found[0]["detail"]


def test_invalid_configuration():
    # Beta1 = 1: the moment never moves, correction
    # divides by zero.
    assert _kinds(
        "With gradient 2 and beta1 1, "
        "the first moment is 0."
    ) == ["invalid_configuration"]
    # Negative v_hat cannot come from squared gradients.
    assert _kinds(
        "With learning rate 0.1, m_hat 0.5 and "
        "v_hat -0.25, the Adam update is 0.1."
    ) == ["invalid_configuration"]
    # Zero denominator with no eps stated.
    assert _kinds(
        "With learning rate 0.1, m_hat 0.5 and "
        "v_hat 0, the Adam update is 0.1."
    ) == ["invalid_configuration"]


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = adam(traces)
    assert result["verdict"] == "errors_found"
    assert result["adam_claims_checked"] == 2
    assert result["adam_claims_correct"] == 1
    assert result["adam_error_rate"] == 0.5
    assert result["by_kind"]["wrong_first_moment"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert adam(traces, agent_name="good")[
        "verdict"] == "clean"
    assert adam(traces, tag="eval")[
        "total_traces"] == 1
    quiet = adam([traces[2]])
    assert quiet["verdict"] == "no_adam_claims"
    assert quiet["adam_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "adam-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/adam").json()
    assert result["by_kind"][
        "wrong_first_moment"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
