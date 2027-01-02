"""KL-divergence audit: grounded, wrong divergence."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.kl_divergence import extract_kl, kl_divergence
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("True distribution p = [0.5, 0.5], predicted "
            "q = [0.9, 0.1], KL divergence 0.5 bits.")
WRONG = ("With p = [0.5, 0.5] and q = [0.9, 0.1], "
         "the KL divergence is 0.5 bits.")
RIGHT = WRONG.replace("is 0.5 bits", "is 0.74 bits")
REQUEST = "What is the KL divergence between the distributions?"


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
    return [f["kind"] for f in extract_kl(text)]


def test_grounded_wrong_kl_passes_judge_not_audit():
    # Every number appears in the evidence, so grounding
    # passes; only the formula sees D_KL = 0.737 bits.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_kl(WRONG)
    assert [f["kind"] for f in found] == ["wrong_kl_divergence"]
    assert "is 0.736966 bits, not 0.5 bits" in found[0]["detail"]


def test_kl_forms_and_asymmetry():
    assert _kinds(RIGHT) == [None]
    # Identical distributions: exactly 0.
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.5, 0.5], "
        "D_KL(p || q) = 0.0 bits.") == [None]
    # The symmetry trap: 0.53 is the reverse divergence.
    found = extract_kl(WRONG.replace("0.5 bits", "0.53 bits"))
    assert [f["kind"] for f in found] == ["wrong_kl_divergence"]
    assert "not symmetric" in found[0]["detail"]
    # ...and stated as reverse, 0.53 is correct.
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.9, 0.1], the "
        "reverse KL divergence is 0.53 bits.") == [None]
    # Percent distributions, relative-entropy wording, nats
    # (0.737 bits * ln 2 = 0.511 nats).
    assert _kinds(
        "With p = [50%, 50%] and q = [90%, 10%], the "
        "relative entropy is about 0.74 bits.") == [None]
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.9, 0.1], the KL "
        "divergence is 0.51 nats.") == [None]
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.9, 0.1], the KL "
        "divergence is 0.74 nats.") == ["wrong_kl_divergence"]


def test_invalid_infinite_mismatch_impossible():
    assert _kinds(
        "With p = [0.5, 0.6] and q = [0.9, 0.1], the KL "
        "divergence is 0.74 bits.") == ["invalid_distribution"]
    # q = 0 on a possible outcome: infinite, not large.
    assert _kinds(
        "With p = [0.5, 0.5] and q = [1, 0], the KL "
        "divergence is 2.0 bits.") == ["infinite_kl_divergence"]
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.2, 0.3, 0.5], the "
        "KL divergence is 0.74 bits.") == ["dimension_mismatch"]
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.9, 0.1], the KL "
        "divergence is -0.5 bits.") == ["impossible_value"]
    # Zero only when identical.
    found = extract_kl(WRONG.replace("0.5 bits", "0.0 bits"))
    assert [f["kind"] for f in found] == ["wrong_kl_divergence"]
    assert "only when p and q are identical" in found[0]["detail"]


def test_rounding_and_bare_claim():
    # Integer rounding honoured: 0.737 rounds to 1.
    assert _kinds(WRONG.replace("0.5 bits", "1 bits")) == [None]
    assert _kinds(
        WRONG.replace("is 0.5", "is about 0.5")
    ) == ["wrong_kl_divergence"]
    # Both distributions needed; no number, no claim.
    assert extract_kl(
        "For [0.5, 0.5], the KL divergence is 0.74 bits.") == []
    assert extract_kl(
        "KL divergence measures drift between "
        "distributions.") == []
    # Distributions inside the claim phrase are not parsed.
    assert extract_kl(
        "The KL divergence between [0.5, 0.5] and "
        "[0.9, 0.1] is 0.74 bits.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")], agent="quiet-agent"),
    ]
    result = kl_divergence(traces)
    assert result["verdict"] == "errors_found"
    assert result["kl_claims_checked"] == 2
    assert result["kl_claims_correct"] == 1
    assert result["kl_error_rate"] == 0.5
    assert result["by_kind"]["wrong_kl_divergence"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert kl_divergence(
        traces, agent_name="good")["verdict"] == "clean"
    assert kl_divergence(traces, tag="eval")[
        "total_traces"] == 1
    quiet = kl_divergence([traces[2]])
    assert quiet["verdict"] == "no_kl_claims"
    assert quiet["kl_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "kl-demo", "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"]["passed"] is True
    result = client.get("/metrics/kl-divergence").json()
    assert result["by_kind"]["wrong_kl_divergence"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
