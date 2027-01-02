"""Adagrad audit: grounded, wrong Adagrad maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.adagrad import adagrad, extract_adagrad
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("Gradient 2, previous accumulator 1, "
            "accumulator is 4.")
WRONG = ("With gradient 2 and previous accumulator 1, "
         "the accumulator is 4.")
RIGHT = ("With gradient 2 and previous accumulator 1, "
         "the accumulator is 5.")
REQUEST = "What is the Adagrad accumulator?"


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
    return [f["kind"] for f in extract_adagrad(text)]


def test_grounded_value_passes_judge_not_audit():
    # 4 is grounded, so judging passes; only recomputing
    # the accumulated sum sees the history was forgotten.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_adagrad(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_accumulator"]
    assert "is 5, not 4" in found[0]["detail"]
    assert "never forgets" in found[0]["detail"]


def test_accumulator_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # Zero start: G = 0 + 2^2 = 4 is correct there.
    assert _kinds(
        "With gradient 2, the accumulator is 4.") == [None]
    # Unsquared gradient: 1 + 2 = 3 instead of 5, named.
    found = extract_adagrad(
        "With gradient 2 and previous accumulator 1, "
        "the accumulator is 3.")
    assert [f["kind"] for f in found] == [
        "wrong_accumulator"]
    assert "never squared" in found[0]["detail"]
    # Averaging instead of summing: (1 + 4) / 2 = 2.5.
    found = extract_adagrad(
        "With gradient 2 and previous accumulator 1, "
        "the accumulator is 2.5.")
    assert "does not average" in found[0]["detail"]
    # No inputs stated: not checkable, not guessed.
    assert extract_adagrad("The accumulator is 5.") == []


def test_effective_learning_rate_claims():
    # 0.1 / sqrt(0.25) = 0.2: accumulator below 1 grows it.
    assert _kinds(
        "With learning rate 0.1 and accumulator 0.25, "
        "the effective learning rate is 0.2.") == [None]
    # Square root dropped: 0.1 / 0.25 = 0.4, named.
    found = extract_adagrad(
        "With learning rate 0.1 and accumulator 0.25, "
        "the effective learning rate is 0.4.")
    assert [f["kind"] for f in found] == [
        "wrong_effective_learning_rate"]
    assert "square root dropped" in found[0]["detail"]
    # Multiplying by the root: 0.1 * 0.5 = 0.05, named.
    found = extract_adagrad(
        "With learning rate 0.1 and accumulator 0.25, "
        "the effective learning rate is 0.05.")
    assert "opposite of Adagrad" in found[0]["detail"]


def test_update_claims():
    # 0.1 * 2 / sqrt(0.25) = 0.4.
    assert _kinds(
        "With learning rate 0.1, gradient 2 and "
        "accumulator 0.25, the Adagrad update is 0.4."
    ) == [None]
    # No accumulator at all is plain SGD: 0.1 * 2 = 0.2.
    found = extract_adagrad(
        "With learning rate 0.1, gradient 2 and "
        "accumulator 0.25, the Adagrad update is 0.2.")
    assert [f["kind"] for f in found] == [
        "wrong_adagrad_update"]
    assert "plain SGD" in found[0]["detail"]
    # G stated through its parts: G = 1 + 4 = 5, so the
    # update is 0.1 * 2 / sqrt(5) = 0.0894... ~ 0.09.
    assert _kinds(
        "With learning rate 0.1, gradient 2 and previous "
        "accumulator 1, the Adagrad update is about 0.09."
    ) == [None]
    # eps guarding a zero accumulator: 0.1*2/0.001 = 200.
    assert _kinds(
        "With learning rate 0.1, gradient 2, "
        "accumulator 0 and eps 0.001, the Adagrad "
        "update is 200.") == [None]


def test_updated_weight_claims():
    # w' = 2 - 0.4 = 1.6: Adagrad subtracts the step.
    assert _kinds(
        "With current weight 2, learning rate 0.1, "
        "gradient 2 and accumulator 0.25, the updated "
        "weight is 1.6.") == [None]
    # Adding the step is gradient ascent, named.
    found = extract_adagrad(
        "With current weight 2, learning rate 0.1, "
        "gradient 2 and accumulator 0.25, the updated "
        "weight is 2.4.")
    assert [f["kind"] for f in found] == [
        "wrong_updated_weight"]
    assert "ASCENT" in found[0]["detail"]


def test_invalid_configuration():
    # Negative accumulator cannot come from squared sums.
    assert _kinds(
        "With learning rate 0.1, gradient 2 and "
        "accumulator -0.25, the Adagrad update is 0.4."
    ) == ["invalid_configuration"]
    # Zero denominator with no eps stated.
    assert _kinds(
        "With learning rate 0.1, gradient 2 and "
        "accumulator 0, the Adagrad update is 0.4."
    ) == ["invalid_configuration"]
    # Non-positive learning rate.
    assert _kinds(
        "With learning rate 0, gradient 2 and "
        "accumulator 0.25, the Adagrad update is 0."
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
    result = adagrad(traces)
    assert result["verdict"] == "errors_found"
    assert result["adagrad_claims_checked"] == 2
    assert result["adagrad_claims_correct"] == 1
    assert result["adagrad_error_rate"] == 0.5
    assert result["by_kind"]["wrong_accumulator"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert adagrad(traces, agent_name="good")[
        "verdict"] == "clean"
    assert adagrad(traces, tag="eval")[
        "total_traces"] == 1
    quiet = adagrad([traces[2]])
    assert quiet["verdict"] == "no_adagrad_claims"
    assert quiet["adagrad_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "adagrad-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/adagrad").json()
    assert result["by_kind"]["wrong_accumulator"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
