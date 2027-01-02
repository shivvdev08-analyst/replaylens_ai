"""RMSprop audit: grounded, wrong RMSprop maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.rmsprop import extract_rmsprop, rmsprop

EVIDENCE = ("Gradient 2, decay 0.9, cache is 3.6.")
WRONG = ("With gradient 2 and decay 0.9, "
         "the cache is 3.6.")
RIGHT = ("With gradient 2 and decay 0.9, "
         "the cache is 0.4.")
REQUEST = "What is the RMSprop cache?"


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
    return [f["kind"] for f in extract_rmsprop(text)]


def test_grounded_value_passes_judge_not_audit():
    # 3.6 is grounded, so judging passes; only recomputing
    # the squared-gradient average sees rho hit g^2
    # instead of the (zero) previous cache.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_rmsprop(WRONG)
    assert [f["kind"] for f in found] == ["wrong_cache"]
    assert "is 0.4, not 3.6" in found[0]["detail"]
    assert "weights are swapped" in found[0]["detail"]


def test_cache_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # Previous cache stated: 0.9 * 1 + 0.1 * 4 = 1.3.
    assert _kinds(
        "With gradient 2, decay 0.9 and previous "
        "cache 1, the cache is 1.3.") == [None]
    # Unsquared gradient: 0.5 * 2 = 1 instead of
    # 0.5 * 4 = 2, named.
    found = extract_rmsprop(
        "With gradient 2 and decay 0.5, "
        "the cache is 1.")
    assert [f["kind"] for f in found] == ["wrong_cache"]
    assert "never squared" in found[0]["detail"]
    # rho alias works too.
    assert _kinds(
        "With gradient 2 and rho 0.9, "
        "the cache is 0.4.") == [None]
    # No inputs stated: not checkable, not guessed.
    assert extract_rmsprop("The cache is 0.4.") == []


def test_effective_learning_rate_claims():
    # 0.1 / sqrt(0.25) = 0.2: cache below 1 grows the rate.
    assert _kinds(
        "With learning rate 0.1 and cache 0.25, "
        "the effective learning rate is 0.2.") == [None]
    # Square root dropped: 0.1 / 0.25 = 0.4, named.
    found = extract_rmsprop(
        "With learning rate 0.1 and cache 0.25, "
        "the effective learning rate is 0.4.")
    assert [f["kind"] for f in found] == [
        "wrong_effective_learning_rate"]
    assert "square root dropped" in found[0]["detail"]
    # Multiplying by the root: 0.1 * 0.5 = 0.05, named.
    found = extract_rmsprop(
        "With learning rate 0.1 and cache 0.25, "
        "the effective learning rate is 0.05.")
    assert "opposite of RMSprop" in found[0]["detail"]


def test_update_claims():
    # 0.1 * 2 / sqrt(0.25) = 0.4.
    assert _kinds(
        "With learning rate 0.1, gradient 2 and "
        "cache 0.25, the RMSprop update is 0.4.") == [None]
    # No cache at all is plain SGD: 0.1 * 2 = 0.2, named.
    found = extract_rmsprop(
        "With learning rate 0.1, gradient 2 and "
        "cache 0.25, the RMSprop update is 0.2.")
    assert [f["kind"] for f in found] == [
        "wrong_rmsprop_update"]
    assert "plain SGD" in found[0]["detail"]
    # eps guarding a zero cache: 0.1 * 2 / 0.001 = 200.
    assert _kinds(
        "With learning rate 0.1, gradient 2, cache 0 "
        "and eps 0.001, the RMSprop update is 200."
    ) == [None]


def test_updated_weight_claims():
    # w' = 2 - 0.4 = 1.6: RMSprop subtracts the step.
    assert _kinds(
        "With current weight 2, learning rate 0.1, "
        "gradient 2 and cache 0.25, the updated "
        "weight is 1.6.") == [None]
    # Adding the step is gradient ascent, named.
    found = extract_rmsprop(
        "With current weight 2, learning rate 0.1, "
        "gradient 2 and cache 0.25, the updated "
        "weight is 2.4.")
    assert [f["kind"] for f in found] == [
        "wrong_updated_weight"]
    assert "ASCENT" in found[0]["detail"]


def test_invalid_configuration():
    # Decay = 1: the cache never moves.
    assert _kinds(
        "With gradient 2 and decay 1, the cache is 0."
    ) == ["invalid_configuration"]
    # Negative cache cannot come from squared gradients.
    assert _kinds(
        "With learning rate 0.1, gradient 2 and "
        "cache -0.25, the RMSprop update is 0.4."
    ) == ["invalid_configuration"]
    # Zero denominator with no eps stated.
    assert _kinds(
        "With learning rate 0.1, gradient 2 and "
        "cache 0, the RMSprop update is 0.4."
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
    result = rmsprop(traces)
    assert result["verdict"] == "errors_found"
    assert result["rmsprop_claims_checked"] == 2
    assert result["rmsprop_claims_correct"] == 1
    assert result["rmsprop_error_rate"] == 0.5
    assert result["by_kind"]["wrong_cache"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert rmsprop(traces, agent_name="good")[
        "verdict"] == "clean"
    assert rmsprop(traces, tag="eval")[
        "total_traces"] == 1
    quiet = rmsprop([traces[2]])
    assert quiet["verdict"] == "no_rmsprop_claims"
    assert quiet["rmsprop_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "rmsprop-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/rmsprop").json()
    assert result["by_kind"]["wrong_cache"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
