"""Attention audit: grounded, wrong attention."""
from fastapi.testclient import TestClient

from app import __version__
from app.attention import attention, extract_attention
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("query [2, 0], keys [[1, 0], [0, 1]], "
            "attention weights [0.88, 0.12].")
WRONG = ("With query [2, 0] and keys [[1, 0], [0, 1]], "
         "the attention weights are [0.88, 0.12].")
RIGHT = ("With query [2, 0] and keys [[1, 0], [0, 1]], "
         "the attention weights are [0.80, 0.20].")
REQUEST = "What are the attention weights?"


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
    return [f["kind"] for f in extract_attention(text)]


def test_grounded_wrong_attention_passes_judge_not_audit():
    # [0.88, 0.12] is grounded, so judging passes; only
    # the formula sees the missing sqrt(d_k) scaling.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_attention(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_attention_weights"]
    assert "[0.80443, 0.19557]" in found[0]["detail"]
    assert "no scaling" in found[0]["detail"]


def test_weights_forms_percent_and_traps():
    assert _kinds(RIGHT) == [None]
    assert _kinds(
        "With query [2, 0] and keys [[1, 0], [0, 1]], "
        "the attention weights are [80%, 20%].") == [None]
    # Divided by d_k instead of sqrt(d_k).
    found = extract_attention(
        "With query [2, 0] and keys [[1, 0], [0, 1]], "
        "the attention weights are [0.73, 0.27].")
    assert [f["kind"] for f in found] == [
        "wrong_attention_weights"]
    assert "instead of sqrt(d_k)" in found[0]["detail"]
    # Uniform named too.
    found = extract_attention(
        "With query [2, 0] and keys [[1, 0], [0, 1]], "
        "the attention weights are [0.5, 0.5].")
    assert "uniform distribution" in found[0]["detail"]


def test_scores_claims():
    assert _kinds(
        "With query [2, 0] and keys [[1, 0], [0, 1]], "
        "the attention scores are [1.41, 0].") == [None]
    found = extract_attention(
        "With query [2, 0] and keys [[1, 0], [0, 1]], "
        "the attention scores are [2, 0].")
    assert [f["kind"] for f in found] == [
        "wrong_attention_scores"]
    assert "raw dot products" in found[0]["detail"]


def test_output_claims_and_traps():
    base = ("With query [2, 0], keys [[1, 0], [0, 1]] "
            "and values [[10, 0], [0, 10]], the "
            "attention output is ")
    assert _kinds(base + "[8.04, 1.96].") == [None]
    # Hard argmax: best value vector outright.
    found = extract_attention(base + "[10, 0].")
    assert [f["kind"] for f in found] == [
        "wrong_attention_output"]
    assert "hard argmax" in found[0]["detail"]
    # Plain average of the values.
    found = extract_attention(base + "[5, 5].")
    assert "plain average" in found[0]["detail"]
    # Unscaled weights: [0.881, 0.119] x values.
    found = extract_attention(base + "[8.81, 1.19].")
    assert "unscaled weights" in found[0]["detail"]


def test_dimension_impossible_and_bare_claim():
    assert _kinds(
        "With query [2, 0, 1] and keys [[1, 0], [0, 1]], "
        "the attention weights are [0.8, 0.2]."
    ) == ["dimension_mismatch"]
    assert _kinds(
        "With query [2, 0] and keys [[1, 0], [0, 1]], "
        "the attention weights are [0.8, 0.1, 0.1]."
    ) == ["dimension_mismatch"]
    assert _kinds(
        "With query [2, 0] and keys [[1, 0], [0, 1]], "
        "the attention weights are [1.2, -0.2]."
    ) == ["impossible_value"]
    assert extract_attention(
        "Attention lets tokens look at each other.") == []
    assert extract_attention(
        "The attention weights are [0.8, 0.2].") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = attention(traces)
    assert result["verdict"] == "errors_found"
    assert result["attention_claims_checked"] == 2
    assert result["attention_claims_correct"] == 1
    assert result["attention_error_rate"] == 0.5
    assert result["by_kind"][
        "wrong_attention_weights"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert attention(traces, agent_name="good")[
        "verdict"] == "clean"
    assert attention(traces, tag="eval")[
        "total_traces"] == 1
    quiet = attention([traces[2]])
    assert quiet["verdict"] == "no_attention_claims"
    assert quiet["attention_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "attention-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/attention").json()
    assert result["by_kind"][
        "wrong_attention_weights"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
