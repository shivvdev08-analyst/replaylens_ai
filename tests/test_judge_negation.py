"""Negation-flip detection (v1.9.0, rule-based-v4): word overlap cannot
see polarity, so a claim reversing the best-matching evidence sentence
is flagged as negation_mismatch — while a claim agreeing with a negated
evidence sentence, or matching a chunk that states both a rule and its
exception, still passes."""
from fastapi.testclient import TestClient

from app.judge import RuleBasedJudge, has_negation, negation_mismatch
from app.main import create_app
from app.models import Step, StepType

REFUND = [
    "Refund policy: customers can request a full refund within 30 days "
    "of purchase. Refunds are paid to the original payment method."
]
WARRANTY = [
    "Warranty: the device includes a 2 year warranty covering "
    "manufacturing defects. Accidental damage is not covered."
]


def _judge(content, evidence, request="What is the refund policy?"):
    step = Step(trace_id="t", type=StepType.output, content=content,
                evidence_chunks=list(evidence))
    return RuleBasedJudge().judge_step(step, request=request)


def test_negation_cues():
    assert has_negation("Customers cannot request a refund.")
    assert has_negation("Refunds aren't available after 30 days.")
    assert has_negation("Accidental damage is not covered.")
    assert not has_negation("Customers can request a full refund.")


def test_negated_claim_against_affirmative_evidence_is_flagged():
    result = _judge(
        "Customers cannot request a full refund within 30 days of purchase.",
        REFUND,
    )
    assert result.passed is False
    assert [f.kind for f in result.flagged_claims] == ["negation_mismatch"]
    # The reason quotes the evidence sentence so a human can verify it.
    assert "customers can request a full refund" in (
        result.flagged_claims[0].reason
    )


def test_affirmative_claim_against_negated_evidence_is_flagged():
    result = _judge(
        "Accidental damage is covered by the warranty.", WARRANTY,
        request="What does the warranty cover?",
    )
    assert result.passed is False
    assert [f.kind for f in result.flagged_claims] == ["negation_mismatch"]


def test_claim_agreeing_with_negated_evidence_passes():
    result = _judge(
        "Accidental damage is not covered by the warranty.", WARRANTY,
        request="Is accidental damage covered by warranty?",
    )
    assert result.passed is True
    assert result.flagged_claims == []


def test_grounded_affirmative_claim_still_passes():
    result = _judge(
        "Customers can request a full refund within 30 days of purchase.",
        REFUND,
    )
    assert result.passed is True


def test_chunk_stating_rule_and_exception_does_not_false_flag():
    evidence = [
        "Standard delivery takes 3 to 5 business days. "
        "Express delivery does not take 3 to 5 business days."
    ]
    assert negation_mismatch(
        "Standard delivery takes 3 to 5 business days.", evidence
    ) is None
    assert negation_mismatch(
        "Express delivery does not take 3 to 5 business days.", evidence
    ) is None


def test_unrelated_negation_is_not_compared():
    # Too little shared vocabulary to claim the evidence sentence is the
    # same statement, so polarity is not judged (overlap rules apply).
    assert negation_mismatch(
        "Our loyalty programme does not grant lounge access.", REFUND
    ) is None
    assert negation_mismatch("Customers cannot request refunds.", []) is None


def test_negation_kind_reaches_metrics_breakdown():
    client = TestClient(create_app(seed=False))
    trace = client.post("/traces", json={
        "agent_name": "qa", "input": "What is the refund policy?",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "Customers cannot request a full refund within "
                   "30 days of purchase.",
        "evidence_chunks": REFUND,
    })
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["status"] == "flagged"
    metrics = client.get("/metrics").json()
    assert metrics["failure_types"]["negation_mismatch"] == 1
    assert client.get("/health").json()["judge"] == "rule-based-v6"
