"""Weight-decay audit: grounded, wrong shrinkage."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.weight_decay import extract_weight_decay, weight_decay

EVIDENCE = ("Weight 4, gradient 2, learning rate 0.5, "
            "weight decay 0.1, updated weight is 3.0.")
WRONG = ("With weight 4, gradient 2, learning rate 0.5 "
         "and weight decay 0.1, the updated weight is "
         "3.0.")
RIGHT = ("With weight 4, gradient 2, learning rate 0.5 "
         "and weight decay 0.1, the updated weight is "
         "2.8.")
REQUEST = "What is the updated weight with weight decay?"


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
    return [f["kind"] for f in extract_weight_decay(text)]


def test_grounded_value_passes_judge_not_audit():
    # 3.0 is grounded, so judging passes; only applying
    # decay sees it is the decay-free SGD step.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_weight_decay(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_updated_weight"]
    assert "is 2.8, not 3" in found[0]["detail"]
    assert "decay forgotten" in found[0]["detail"]


def test_updated_weight_traps():
    assert _kinds(RIGHT) == [None]
    # Decay amount without the learning rate: 4-1-0.4.
    found = extract_weight_decay(
        "With weight 4, gradient 2, learning rate 0.5 "
        "and weight decay 0.1, the updated weight is "
        "2.6.")
    assert "without the learning rate" in found[0]["detail"]
    # Sign flip inside the gradient: 4-0.5*(2-0.4)=3.2.
    found = extract_weight_decay(
        "With weight 4, gradient 2, learning rate 0.5 "
        "and weight decay 0.1, the updated weight is "
        "3.2.")
    assert "pulls toward zero" in found[0]["detail"]
    # No decay inputs stated: not checkable.
    assert extract_weight_decay(
        "The updated weight is 2.8.") == []


def test_decay_term_and_penalty_claims():
    assert _kinds(
        "With weight 4 and weight decay 0.1, the decay "
        "term is 0.4.") == [None]
    # lr folded into the term: 0.5*0.1*4 = 0.2.
    found = extract_weight_decay(
        "With weight 4, learning rate 0.5 and lambda "
        "0.1, the decay term is 0.2.")
    assert [f["kind"] for f in found] == ["wrong_decay_term"]
    assert "learning rate folded in" in found[0]["detail"]
    assert _kinds(
        "With weight 4 and lambda 0.1, the L2 penalty "
        "is 0.8.") == [None]
    # Half dropped: 0.1*16 = 1.6.
    found = extract_weight_decay(
        "With weight 4 and lambda 0.1, the L2 penalty "
        "is 1.6.")
    assert [f["kind"] for f in found] == ["wrong_penalty"]
    assert "half dropped" in found[0]["detail"]


def test_shrink_factor_and_decayed_weight_claims():
    assert _kinds(
        "With learning rate 0.5 and weight decay 0.1, "
        "the shrink factor is 0.95.") == [None]
    found = extract_weight_decay(
        "With learning rate 0.5 and weight decay 0.1, "
        "the shrink factor is 1.05.")
    assert [f["kind"] for f in found] == [
        "wrong_shrink_factor"]
    assert "GROWS" in found[0]["detail"]
    assert _kinds(
        "With weight 4, learning rate 0.5 and weight "
        "decay 0.1, the decayed weight is 3.8.") == [None]
    # lr dropped: 4 - 0.4 = 3.6.
    found = extract_weight_decay(
        "With weight 4, learning rate 0.5 and weight "
        "decay 0.1, the decayed weight is 3.6.")
    assert [f["kind"] for f in found] == [
        "wrong_decayed_weight"]
    assert "learning rate dropped" in found[0]["detail"]


def test_decay_amount_claims():
    assert _kinds(
        "With weight 4, learning rate 0.5 and weight "
        "decay 0.1, the weight shrinks by 0.2.") == [None]
    # lambda*w quoted as the amount: lr dropped.
    found = extract_weight_decay(
        "With weight 4, learning rate 0.5 and weight "
        "decay 0.1, the decay amount is 0.4.")
    assert [f["kind"] for f in found] == [
        "wrong_decay_amount"]
    assert "learning rate dropped" in found[0]["detail"]


def test_invalid_configuration():
    # Negative lambda rewards large weights.
    assert _kinds(
        "With weight 4 and weight decay -0.1, the decay "
        "term is -0.4.") == ["invalid_configuration"]
    # lr*lambda above 1 flips the sign every step.
    assert _kinds(
        "With learning rate 0.5 and weight decay 3, "
        "the shrink factor is -0.5.") == [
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
    result = weight_decay(traces)
    assert result["verdict"] == "errors_found"
    assert result["weight_decay_claims_checked"] == 2
    assert result["weight_decay_claims_correct"] == 1
    assert result["weight_decay_error_rate"] == 0.5
    assert result["by_kind"]["wrong_updated_weight"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert weight_decay(traces, agent_name="good")[
        "verdict"] == "clean"
    assert weight_decay(traces, tag="eval")[
        "total_traces"] == 1
    quiet = weight_decay([traces[2]])
    assert quiet["verdict"] == "no_weight_decay_claims"
    assert quiet["weight_decay_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "decay-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/weight-decay").json()
    assert result["by_kind"]["wrong_updated_weight"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
