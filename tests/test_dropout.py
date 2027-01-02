"""Dropout audit: grounded, wrong dropout maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.dropout import dropout, extract_dropout
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("Input 10, keep probability 0.5, "
            "dropout output is 5.")
WRONG = ("With input 10 and keep probability 0.5, "
         "the dropout output is 5.")
RIGHT = ("With input 10 and keep probability 0.5, "
         "the dropout output is 20.")
REQUEST = "What is the dropout output?"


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
    return [f["kind"] for f in extract_dropout(text)]


def test_grounded_value_passes_judge_not_audit():
    # 5 is grounded, so judging passes; only dividing by
    # the keep probability sees the scale went backwards.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_dropout(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_dropout_output"]
    assert "is 20, not 5" in found[0]["detail"]
    assert "multiplying by the keep probability" in \
        found[0]["detail"]


def test_output_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # Drop rate stated: q = 1 - 0.2, 10 / 0.8 = 12.5.
    assert _kinds(
        "With input 10 and dropout rate 0.2, "
        "the dropout output is 12.5.") == [None]
    # Percent rate read as a probability.
    assert _kinds(
        "With input 10 and dropout rate 50%, "
        "the dropout output is 20.") == [None]
    # p-vs-q swap named: 10 / 0.2 = 50.
    found = extract_dropout(
        "With input 10 and dropout rate 0.2, "
        "the dropout output is 50.")
    assert "p-vs-q swap" in found[0]["detail"]
    # Unscaled input named.
    found = extract_dropout(
        "With input 10 and keep probability 0.5, "
        "the dropout output is 10.")
    assert "unscaled input" in found[0]["detail"]
    # Dropped neuron: mask zeroes it, scaling is wrong.
    assert _kinds(
        "With input 10, keep probability 0.5 and mask 0, "
        "the dropout output is 0.") == [None]
    found = extract_dropout(
        "With input 10, keep probability 0.5 and mask 0, "
        "the dropout output is 20.")
    assert [f["kind"] for f in found] == [
        "wrong_dropout_output"]
    assert "dropped neuron" in found[0]["detail"]
    # No inputs stated: not checkable, not guessed.
    assert extract_dropout(
        "The dropout output is 20.") == []


def test_expected_output_claims():
    # E[y] = x under inverted dropout.
    assert _kinds(
        "With input 10 and keep probability 0.5, "
        "the expected dropout output is 10.") == [None]
    # Unscaled expectation q * x = 5 named.
    found = extract_dropout(
        "With input 10 and keep probability 0.5, "
        "the expected dropout output is 5.")
    assert [f["kind"] for f in found] == [
        "wrong_expected_output"]
    assert "WITHOUT the inverted-dropout scale" in \
        found[0]["detail"]


def test_kept_count_claims():
    # 100 * 0.7 = 70 kept at drop rate 0.3.
    assert _kinds(
        "With 100 units and dropout rate 0.3, the "
        "expected number of kept units is 70.") == [None]
    # Dropped count quoted as kept, named.
    found = extract_dropout(
        "With 100 units and dropout rate 0.3, the "
        "expected number of kept units is 30.")
    assert [f["kind"] for f in found] == ["wrong_kept_count"]
    assert "DROPPED count" in found[0]["detail"]


def test_eval_output_claims():
    # Dropout off at inference: output is the input.
    assert _kinds(
        "With input 10 and dropout rate 0.5, "
        "the eval output is 10.") == [None]
    # Training scale re-applied at inference, named.
    found = extract_dropout(
        "With input 10 and dropout rate 0.5, "
        "the inference output is 20.")
    assert [f["kind"] for f in found] == ["wrong_eval_output"]
    assert "again at inference" in found[0]["detail"]


def test_variance_claims():
    # Var[y] = 4 * 0.5 / 0.5 = 4.
    assert _kinds(
        "With input 2 and keep probability 0.5, "
        "the dropout variance is 4.") == [None]
    # Unscaled Bernoulli variance x^2 q (1 - q) = 1 named.
    found = extract_dropout(
        "With input 2 and keep probability 0.5, "
        "the dropout variance is 1.")
    assert [f["kind"] for f in found] == [
        "wrong_dropout_variance"]
    assert "WITHOUT the inverted-dropout scale" in \
        found[0]["detail"]


def test_invalid_configuration():
    # Keep probability 0: 1 / q divides by zero.
    assert _kinds(
        "With input 10 and keep probability 0, "
        "the dropout output is 0."
    ) == ["invalid_configuration"]
    # Probability outside [0, 1].
    assert _kinds(
        "With input 10 and dropout rate 1.5, "
        "the dropout output is 20."
    ) == ["invalid_configuration"]
    # Stated p and q that do not sum to 1.
    assert _kinds(
        "With input 10, keep probability 0.5 and "
        "dropout rate 0.3, the dropout output is 20."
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
    result = dropout(traces)
    assert result["verdict"] == "errors_found"
    assert result["dropout_claims_checked"] == 2
    assert result["dropout_claims_correct"] == 1
    assert result["dropout_error_rate"] == 0.5
    assert result["by_kind"]["wrong_dropout_output"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert dropout(traces, agent_name="good")[
        "verdict"] == "clean"
    assert dropout(traces, tag="eval")[
        "total_traces"] == 1
    quiet = dropout([traces[2]])
    assert quiet["verdict"] == "no_dropout_claims"
    assert quiet["dropout_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "dropout-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/dropout").json()
    assert result["by_kind"][
        "wrong_dropout_output"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
