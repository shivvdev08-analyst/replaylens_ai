"""Mutual-information audit: grounded, wrong MI."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.mutual_information import extract_mi, mutual_information

EVIDENCE = ("joint distribution [[0.4, 0.1], [0.1, 0.4]], "
            "mutual information 0.72 bits.")
WRONG = ("For the joint distribution [[0.4, 0.1], [0.1, 0.4]], "
         "the mutual information is 0.72 bits.")
RIGHT = WRONG.replace("is 0.72 bits", "is 0.28 bits")
REQUEST = "What is the mutual information?"


def _trace(steps, agent="lm-agent", tags=(), input_text=REQUEST):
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
    return [f["kind"] for f in extract_mi(text)]


def test_grounded_wrong_mi_passes_judge_not_audit():
    # 0.72 is grounded (it is H(X|Y)), so judging passes;
    # only the formula sees I(X;Y) = 0.278 bits.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_mi(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_mutual_information"]
    assert "is 0.278072 bits, not 0.72 bits" in found[0]["detail"]
    assert "conditional entropy H(X|Y)" in found[0]["detail"]


def test_mi_forms_independence_and_perfect_correlation():
    assert _kinds(RIGHT) == [None]
    # Independent: exactly 0. Perfectly correlated: 1 bit,
    # the full marginal entropy.
    assert _kinds(
        "For [[0.25, 0.25], [0.25, 0.25]], the mutual "
        "information is 0.0 bits.") == [None]
    assert _kinds(
        "For [[0.5, 0], [0, 0.5]], I(X;Y) = 1.0 bits."
    ) == [None]
    # Percent entries, about, nats (0.278 * ln 2 = 0.193).
    assert _kinds(
        "For [[40%, 10%], [10%, 40%]], the mutual "
        "information is about 0.28 bits.") == [None]
    assert _kinds(WRONG.replace("0.72 bits", "0.19 nats")) == [None]
    assert _kinds(
        WRONG.replace("0.72 bits", "0.28 nats")
    ) == ["wrong_mutual_information"]


def test_conditional_entropy_and_traps():
    # H(X|Y) = 1.722 - 1 = 0.722 here.
    assert _kinds(
        "For [[0.4, 0.1], [0.1, 0.4]], the conditional "
        "entropy is 0.72 bits.") == [None]
    assert _kinds(
        "For [[0.4, 0.1], [0.1, 0.4]], H(Y|X) = 0.72 bits."
    ) == [None]
    found = extract_mi(
        "For [[0.4, 0.1], [0.1, 0.4]], the conditional "
        "entropy is 0.28 bits.")
    assert [f["kind"] for f in found] == [
        "wrong_conditional_entropy"]
    assert "mutual information I(X;Y)" in found[0]["detail"]
    # Joint entropy (1.72) and marginal (1.0) quoted as MI.
    found = extract_mi(WRONG.replace("0.72 bits", "1.72 bits"))
    assert "joint entropy H(X,Y)" in found[0]["detail"]
    assert "never exceed either marginal" in found[0]["detail"]
    found = extract_mi(WRONG.replace("0.72 bits", "1.0 bits"))
    assert "marginal entropy H(X)" in found[0]["detail"]


def test_invalid_and_impossible():
    assert _kinds(
        "For [[0.4, 0.1], [0.1]], the mutual information "
        "is 0.28 bits.") == ["invalid_joint_distribution"]
    assert _kinds(
        "For [[0.4, 0.2], [0.1, 0.4]], the mutual "
        "information is 0.28 bits."
    ) == ["invalid_joint_distribution"]
    assert _kinds(
        WRONG.replace("0.72 bits", "-0.1 bits")
    ) == ["impossible_value"]
    found = extract_mi(WRONG.replace("0.72 bits", "0.0 bits"))
    assert [f["kind"] for f in found] == [
        "wrong_mutual_information"]
    assert "only when X and Y are independent" in (
        found[0]["detail"])


def test_rounding_and_bare_claim():
    assert _kinds(WRONG.replace("0.72 bits", "0 bits")) == [None]
    assert extract_mi(
        "The mutual information is 0.28 bits.") == []
    assert extract_mi(
        "Mutual information measures shared information.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")], agent="quiet-agent"),
    ]
    result = mutual_information(traces)
    assert result["verdict"] == "errors_found"
    assert result["mi_claims_checked"] == 2
    assert result["mi_claims_correct"] == 1
    assert result["mi_error_rate"] == 0.5
    assert result["by_kind"]["wrong_mutual_information"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert mutual_information(
        traces, agent_name="good")["verdict"] == "clean"
    assert mutual_information(traces, tag="eval")[
        "total_traces"] == 1
    quiet = mutual_information([traces[2]])
    assert quiet["verdict"] == "no_mi_claims"
    assert quiet["mi_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "mi-demo", "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"]["passed"] is True
    result = client.get("/metrics/mutual-information").json()
    assert result["by_kind"]["wrong_mutual_information"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
