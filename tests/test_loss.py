"""Loss audit: grounded numbers, wrong loss maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.loss import extract_loss, loss
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("True label 1, predicted probability 0.9, "
            "binary cross-entropy loss is 0.9.")
WRONG = ("With true label 1 and predicted probability 0.9, "
         "the binary cross-entropy loss is 0.9.")
RIGHT = ("With true label 1 and predicted probability 0.9, "
         "the binary cross-entropy loss is 0.105.")
REQUEST = "What is the binary cross-entropy loss?"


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
    return [f["kind"] for f in extract_loss(text)]


def test_grounded_probability_passes_judge_not_audit():
    # 0.9 is grounded, so judging passes; only -ln(0.9)
    # sees the probability was quoted as its own loss.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_loss(WRONG)
    assert [f["kind"] for f in found] == ["wrong_loss_value"]
    assert "is 0.105361, not 0.9" in found[0]["detail"]
    assert "probability itself" in found[0]["detail"]


def test_bce_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # Negative label: loss uses 1 - p. -ln(0.1) = 2.303.
    assert _kinds(
        "With label 0 and predicted probability 0.9, "
        "the log loss is 2.303.") == [None]
    # Wrong side named: -ln(0.1) for a positive label.
    found = extract_loss(
        "With label 1 and predicted probability 0.9, "
        "the log loss is 2.303.")
    assert "wrong-side" in found[0]["detail"]
    # Functional form.
    assert _kinds("BCE(y=1, p=0.9) is 0.105.") == [None]
    # Bits quoted as nats named; stated bits accepted.
    found = extract_loss(
        "With label 1 and p = 0.9, the BCE loss is 0.152.")
    assert "bits" in found[0]["detail"]
    assert _kinds(
        "With label 1 and p = 0.9, the BCE loss is "
        "0.152 bits.") == [None]
    # Categorical: -ln(true-class probability).
    assert _kinds(
        "The true-class probability is 0.7, so the "
        "cross-entropy loss is 0.357.") == [None]
    # No inputs stated: not checkable, not guessed.
    assert extract_loss(
        "The binary cross-entropy loss is 0.105.") == []
    # Distribution cross-entropy is the entropy audit's job.
    assert extract_loss(
        "The cross-entropy loss is 0.357 for this "
        "distribution.") == []


def test_hinge_claims():
    # max(0, 1 - 1*0.5) = 0.5.
    assert _kinds(
        "With label 1 and score 0.5, the hinge loss "
        "is 0.5.") == [None]
    # Margin past 1: floored at 0, not -1.
    assert _kinds(
        "With label 1 and score 2, the hinge loss "
        "is 0.") == [None]
    found = extract_loss(
        "With label 1 and score 2, the hinge loss "
        "is -1.")
    assert [f["kind"] for f in found] == ["impossible_value"]
    # Negative example: y*f = 0.5, loss 0.5; ignoring the
    # label sign gives 1.5 and is named.
    assert _kinds(
        "With label -1 and score -0.5, the hinge loss "
        "is 0.5.") == [None]
    found = extract_loss(
        "With label -1 and score -0.5, the hinge loss "
        "is 1.5.")
    assert "label sign" in found[0]["detail"]


def test_impossible_and_invalid():
    # Negative BCE is impossible.
    assert _kinds(
        "With label 1 and p = 0.9, the BCE loss is -0.105."
    ) == ["impossible_value"]
    # Probability 0 on the true class: infinite, not finite.
    found = extract_loss(
        "With label 1 and p = 0, the BCE loss is 10.")
    assert [f["kind"] for f in found] == ["impossible_value"]
    assert "infinite" in found[0]["detail"]
    # Probability outside [0, 1].
    assert _kinds(
        "With label 1 and p = 1.2, the BCE loss is 0."
    ) == ["invalid_configuration"]
    # BCE label must be 0/1; hinge label must be -1/+1.
    assert _kinds(
        "With label -1 and p = 0.9, the BCE loss is 0.105."
    ) == ["invalid_configuration"]
    assert _kinds(
        "With label 0 and score 0.5, the hinge loss is 0.5."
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
    result = loss(traces)
    assert result["verdict"] == "errors_found"
    assert result["loss_claims_checked"] == 2
    assert result["loss_claims_correct"] == 1
    assert result["loss_error_rate"] == 0.5
    assert result["by_kind"]["wrong_loss_value"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert loss(traces, agent_name="good")[
        "verdict"] == "clean"
    assert loss(traces, tag="eval")["total_traces"] == 1
    quiet = loss([traces[2]])
    assert quiet["verdict"] == "no_loss_claims"
    assert quiet["loss_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "loss-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/loss").json()
    assert result["by_kind"]["wrong_loss_value"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
