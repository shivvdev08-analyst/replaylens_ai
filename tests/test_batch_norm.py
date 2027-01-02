"""Batch-norm audit: grounded, wrong BN maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.batch_norm import batch_norm, extract_batch_norm
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("Input 10, mean 6, variance 4, "
            "normalized value is 1.")
WRONG = ("With input 10, mean 6 and variance 4, "
         "the normalized value is 1.")
RIGHT = ("With input 10, mean 6 and variance 4, "
         "the normalized value is 2.")
REQUEST = "What is the normalized value?"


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
    return [f["kind"] for f in extract_batch_norm(text)]


def test_grounded_value_passes_judge_not_audit():
    # 1 is grounded, so judging passes; only the square
    # root sees the variance was used as the denominator.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_batch_norm(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_normalized_value"]
    assert "is 2, not 1" in found[0]["detail"]
    assert "dividing by the variance" in found[0]["detail"]


def test_normalized_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # Standard deviation stated instead of variance.
    assert _kinds(
        "With input 10, mean 6 and standard deviation 2, "
        "x_hat is 2.") == [None]
    # Eps inside the root: (10-6)/sqrt(3+1) = 2.
    assert _kinds(
        "With input 10, mean 6, variance 3 and eps 1, "
        "the normalized value is 2.") == [None]
    # Uncentred x/std = 5 named.
    found = extract_batch_norm(
        "With input 10, mean 6 and variance 4, "
        "the normalized value is 5.")
    assert "uncentred" in found[0]["detail"]
    # Sign flip named; centred-but-unscaled named.
    found = extract_batch_norm(
        "With input 10, mean 6 and variance 4, "
        "the normalized value is -2.")
    assert "sign-flipped" in found[0]["detail"]
    found = extract_batch_norm(
        "With input 10, mean 6 and variance 4, "
        "the normalized value is 4.")
    assert "unscaled" in found[0]["detail"]
    # No inputs stated: not checkable, not guessed.
    assert extract_batch_norm(
        "The normalized value is 2.") == []


def test_output_claims():
    # y = 3 * 2 + 1 = 7.
    assert _kinds(
        "With input 10, mean 6, variance 4, gamma 3 and "
        "beta 1, the batch norm output is 7.") == [None]
    # Stated x_hat alone also supports the output claim.
    assert _kinds(
        "With x_hat = 2, gamma 3 and beta 1, the batch "
        "normalization output is 7.") == [None]
    # Swapped: beta * x_hat + gamma = 5, named.
    found = extract_batch_norm(
        "With input 10, mean 6, variance 4, gamma 3 and "
        "beta 1, the batch norm output is 5.")
    assert [f["kind"] for f in found] == [
        "wrong_batch_norm_output"]
    assert "swapped" in found[0]["detail"]
    # Bare x_hat named.
    found = extract_batch_norm(
        "With input 10, mean 6, variance 4, gamma 3 and "
        "beta 1, the batch norm output is 2.")
    assert "bare normalized" in found[0]["detail"]


def test_running_statistic_claims():
    # (1 - 0.1) * 5 + 0.1 * 9 = 5.4.
    assert _kinds(
        "With running mean 5, batch mean 9 and momentum "
        "0.1, the updated running mean is 5.4.") == [None]
    # Claim first: its value is not read as the old value.
    assert _kinds(
        "The updated running mean is 5.4 given running "
        "mean 5, batch mean 9 and momentum 0.1.") == [None]
    # Momentum swapped: 0.1*5 + 0.9*9 = 8.6, named.
    found = extract_batch_norm(
        "With running mean 5, batch mean 9 and momentum "
        "0.1, the updated running mean is 8.6.")
    assert [f["kind"] for f in found] == [
        "wrong_running_statistic"]
    assert "momentum swapped" in found[0]["detail"]
    # Running variance, same update.
    assert _kinds(
        "With running variance 4, batch variance 9 and "
        "momentum 0.1, the updated running variance is "
        "4.5.") == [None]


def test_invalid_configuration():
    # Constant batch, no eps: division by zero.
    assert _kinds(
        "With input 6, mean 6 and variance 0, "
        "the normalized value is 0."
    ) == ["invalid_configuration"]
    # Negative variance / eps / momentum outside [0, 1].
    assert _kinds(
        "With input 10, mean 6 and variance -4, "
        "the normalized value is 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "With running mean 5, batch mean 9 and momentum "
        "1.5, the updated running mean is 11."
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
    result = batch_norm(traces)
    assert result["verdict"] == "errors_found"
    assert result["batch_norm_claims_checked"] == 2
    assert result["batch_norm_claims_correct"] == 1
    assert result["batch_norm_error_rate"] == 0.5
    assert result["by_kind"]["wrong_normalized_value"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert batch_norm(traces, agent_name="good")[
        "verdict"] == "clean"
    assert batch_norm(traces, tag="eval")[
        "total_traces"] == 1
    quiet = batch_norm([traces[2]])
    assert quiet["verdict"] == "no_batch_norm_claims"
    assert quiet["batch_norm_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "batch-norm-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/batch-norm").json()
    assert result["by_kind"][
        "wrong_normalized_value"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
