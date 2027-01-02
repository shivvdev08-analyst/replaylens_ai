"""Entropy audit: grounded numbers, wrong entropy."""
from fastapi.testclient import TestClient

from app import __version__
from app.entropy import entropy, extract_entropy
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The model output distribution is [0.5, 0.5] "
            "with entropy 0.5 bits.")
WRONG = ("For the distribution [0.5, 0.5], "
         "the entropy is 0.5 bits.")
RIGHT = WRONG.replace("is 0.5 bits", "is 1.0 bits")
REQUEST = "What is the entropy of the distribution?"


def _trace(steps, agent="lm-agent", tags=(), input_text=REQUEST):
    trace = Trace(agent_name=agent, input=input_text, tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type, content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed, groundedness_score=0.9)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def _kinds(text):
    return [f["kind"] for f in extract_entropy(text)]


def test_probability_quoted_as_entropy_passes_judge_not_audit():
    # Every number appears in the evidence, so grounding
    # passes; only the formula sees a fair coin carries
    # exactly 1 bit, not 0.5.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_entropy(WRONG)
    assert [f["kind"] for f in found] == ["wrong_entropy"]
    assert "is 1 bits, not 0.5 bits" in found[0]["detail"]


def test_entropy_forms():
    assert _kinds(RIGHT) == [None]
    # Uniform over 4 outcomes: log2(4) = 2 bits, not 4.
    assert _kinds(
        "For [0.25, 0.25, 0.25, 0.25], the entropy is "
        "2.0 bits.") == [None]
    assert _kinds(
        "For [0.25, 0.25, 0.25, 0.25], the entropy is "
        "4.0 bits.") == ["wrong_entropy"]
    # Deterministic: zero-probability outcomes add nothing.
    assert _kinds(
        "For [1, 0], the entropy is 0.0 bits.") == [None]
    # Percent distribution and nats (ln 2 = 0.693).
    assert _kinds(
        "For [50%, 50%], the Shannon entropy is 1.0 "
        "bits.") == [None]
    assert _kinds(
        "For [0.5, 0.5], the entropy is 0.69 nats.") == [None]
    assert _kinds(
        "For [0.5, 0.5], the entropy is 1.0 nats."
    ) == ["wrong_entropy"]
    # Skewed coin: H = 0.881 bits.
    assert _kinds(
        "For [0.7, 0.3], the entropy is 0.88 bits.") == [None]


def test_cross_entropy_and_perplexity():
    # q = p: cross-entropy equals entropy (1 bit).
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.5, 0.5], the "
        "cross-entropy is 1.0 bits.") == [None]
    # Confident wrong q costs more: -(0.5 log2 0.9 +
    # 0.5 log2 0.1) = 1.737 bits, never below H(p) = 1.
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.9, 0.1], the "
        "cross-entropy is 1.74 bits.") == [None]
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.9, 0.1], the "
        "cross-entropy is 0.5 bits.") == ["wrong_cross_entropy"]
    # Perplexity: fair coin 2, deterministic 1, uniform-4 is 4.
    assert _kinds(
        "For [0.5, 0.5], the perplexity is 2.0.") == [None]
    assert _kinds(
        "For [0.5, 0.5], the perplexity is 1.0."
    ) == ["wrong_perplexity"]
    assert _kinds(
        "For [0.25, 0.25, 0.25, 0.25], the perplexity is "
        "4.0.") == [None]


def test_invalid_infinite_mismatch_impossible():
    # Probabilities must sum to 1.
    assert _kinds(
        "For [0.5, 0.6], the entropy is 1.0 bits."
    ) == ["invalid_distribution"]
    assert _kinds(
        "For [1.5, -0.5], the entropy is 0.0 bits."
    ) == ["invalid_distribution"]
    # q = 0 on a possible outcome: infinite loss.
    assert _kinds(
        "With p = [0.5, 0.5] and q = [1, 0], the "
        "cross-entropy is 10.0 bits."
    ) == ["infinite_cross_entropy"]
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.2, 0.3, 0.5], the "
        "cross-entropy is 1.0 bits.") == ["dimension_mismatch"]
    assert _kinds(
        "For [0.5, 0.5], the entropy is -1.0 bits."
    ) == ["impossible_value"]
    assert _kinds(
        "For [0.5, 0.5], the perplexity is 0.5."
    ) == ["impossible_value"]


def test_rounding_and_bare_claim():
    # Integer rounding honoured: 0.881 rounds to 1.
    assert _kinds(
        "For [0.7, 0.3], the entropy is 1 bits.") == [None]
    # About = 5% tolerance.
    assert _kinds(
        "For [0.7, 0.3], the entropy is about 0.92 bits."
    ) == [None]
    assert _kinds(
        "For [0.7, 0.3], the entropy is about 0.5 bits."
    ) == ["wrong_entropy"]
    # No distribution stated: not a checkable claim.
    assert extract_entropy("The entropy is 1.0 bits.") == []
    # Cross-entropy needs both distributions.
    assert extract_entropy(
        "For [0.5, 0.5], the cross-entropy is 1.0 bits.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")], agent="quiet-agent"),
    ]
    result = entropy(traces)
    assert result["verdict"] == "errors_found"
    assert result["entropy_claims_checked"] == 2
    assert result["entropy_claims_correct"] == 1
    assert result["entropy_error_rate"] == 0.5
    assert result["by_kind"]["wrong_entropy"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert entropy(traces, agent_name="good")["verdict"] == "clean"
    assert entropy(traces, tag="eval")["total_traces"] == 1
    quiet = entropy([traces[2]])
    assert quiet["verdict"] == "no_entropy_claims"
    assert quiet["entropy_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "entropy-demo", "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"]["passed"] is True
    result = client.get("/metrics/entropy").json()
    assert result["by_kind"]["wrong_entropy"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
