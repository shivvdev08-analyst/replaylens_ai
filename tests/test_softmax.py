"""Softmax audit: grounded numbers, wrong softmax."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.softmax import extract_softmax, softmax

EVIDENCE = ("logits [1, 2, 3], softmax probabilities "
            "[0.17, 0.33, 0.5].")
WRONG = "The softmax of [1, 2, 3] is [0.17, 0.33, 0.5]."
RIGHT = "The softmax of [1, 2, 3] is [0.09, 0.24, 0.67]."
REQUEST = "What is the softmax of the logits?"


def _trace(steps, agent="lm-agent", tags=(),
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
    return [f["kind"] for f in extract_softmax(text)]


def test_grounded_wrong_softmax_passes_judge_not_audit():
    # [0.17, 0.33, 0.5] is grounded, so judging passes;
    # only the formula sees z/sum(z) instead of softmax.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_softmax(WRONG)
    assert [f["kind"] for f in found] == ["wrong_softmax"]
    assert "[0.090031, 0.244728, 0.665241]" in (
        found[0]["detail"])
    assert "divided by the sum of the logits" in (
        found[0]["detail"])


def test_softmax_forms_percent_and_traps():
    assert _kinds(RIGHT) == [None]
    assert _kinds(
        "softmax([1, 2, 3]) = [9%, 24%, 67%].") == [None]
    assert _kinds(
        "The softmax of [0, 0, 0] is about "
        "[0.33, 0.33, 0.33].") == [None]
    # Sigmoid per logit: sums to 2.56, not 1.
    found = extract_softmax(
        "The softmax of [1, 2, 3] is [0.73, 0.88, 0.95].")
    assert [f["kind"] for f in found] == ["wrong_softmax"]
    assert "sigmoid applied to each logit" in (
        found[0]["detail"])
    # Uniform and unnormalised exp(z) named too.
    found = extract_softmax(
        "The softmax of [1, 2, 3] is [0.33, 0.33, 0.33].")
    assert "uniform distribution" in found[0]["detail"]


def test_temperature_and_log_softmax():
    # T=2 flattens: [0.186, 0.307, 0.506].
    assert _kinds(
        "The softmax with temperature 2 of [1, 2, 3] is "
        "[0.19, 0.31, 0.51].") == [None]
    # No-temperature answer quoted at T=2.
    found = extract_softmax(
        "The softmax with temperature 2 of [1, 2, 3] is "
        "[0.09, 0.24, 0.67].")
    assert [f["kind"] for f in found] == ["wrong_softmax"]
    assert "no temperature" in found[0]["detail"]
    assert _kinds(
        "The log-softmax of [1, 2, 3] is "
        "[-2.41, -1.41, -0.41].") == [None]
    assert _kinds(
        "The log-softmax of [1, 2, 3] is "
        "[0.09, 0.24, 0.67].") == ["impossible_value"]


def test_sigmoid_claims():
    assert _kinds("sigmoid(0) is 0.5.") == [None]
    assert _kinds("The sigmoid of 2 is 0.88.") == [None]
    assert _kinds("sigmoid(-2) = 12%.") == [None]
    found = extract_softmax("sigmoid(0) is 0.0.")
    assert [f["kind"] for f in found] == ["wrong_sigmoid"]
    assert "exactly 0.5" in found[0]["detail"]
    assert _kinds("sigmoid(2) is 1.88.") == [
        "impossible_value"]


def test_invalid_dimension_and_bare_claim():
    assert _kinds(
        "The softmax with temperature 0 of [1, 2, 3] is "
        "[0.09, 0.24, 0.67].") == ["invalid_temperature"]
    assert _kinds(
        "The softmax of [1, 2, 3] is [0.09, 0.91]."
    ) == ["dimension_mismatch"]
    assert _kinds(
        "The softmax of [1, 2, 3] is [0.09, 0.24, 1.67]."
    ) == ["impossible_value"]
    assert extract_softmax(
        "Softmax turns logits into probabilities.") == []
    assert extract_softmax(
        "The softmax probabilities are [0.09, 0.24, 0.67]."
    ) == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = softmax(traces)
    assert result["verdict"] == "errors_found"
    assert result["softmax_claims_checked"] == 2
    assert result["softmax_claims_correct"] == 1
    assert result["softmax_error_rate"] == 0.5
    assert result["by_kind"]["wrong_softmax"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert softmax(traces, agent_name="good")[
        "verdict"] == "clean"
    assert softmax(traces, tag="eval")[
        "total_traces"] == 1
    quiet = softmax([traces[2]])
    assert quiet["verdict"] == "no_softmax_claims"
    assert quiet["softmax_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "softmax-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/softmax").json()
    assert result["by_kind"]["wrong_softmax"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
