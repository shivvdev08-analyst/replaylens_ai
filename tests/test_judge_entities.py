"""Invented-entity flags: entities named in an output but absent from the
retrieved evidence are flagged, even when word overlap is otherwise high."""
from fastapi.testclient import TestClient

from app.judge import RuleBasedJudge, extract_entities
from app.main import create_app
from app.models import Step, StepType

EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase. Refunds are processed to the original payment method."
]


def _judge(content, evidence=EVIDENCE):
    step = Step(
        trace_id="t1", type=StepType.output, content=content,
        evidence_chunks=evidence,
    )
    return RuleBasedJudge().judge_step(step)


def test_extract_entities_skips_sentence_initial_word():
    assert extract_entities(
        "Customers can request a full refund within 30 days of purchase."
    ) == []
    assert extract_entities(
        "Acme Corp offers refunds under GDPR rules."
    ) == ["Acme Corp", "GDPR"]


def test_invented_entity_flagged_despite_high_overlap():
    result = _judge(
        "Customers can request a full refund within 30 days of purchase "
        "through AcmePay."
    )
    assert result.passed is False
    assert len(result.flagged_claims) == 1
    flag = result.flagged_claims[0]
    assert flag.kind == "invented_entity"
    assert "AcmePay" in flag.reason


def test_entity_present_in_evidence_passes():
    result = _judge(
        "Customers can request a full refund within 30 days of purchase "
        "through Stripe.",
        evidence=[
            "Refund policy: customers can request a full refund within 30 "
            "days of purchase through Stripe."
        ],
    )
    assert result.passed is True
    assert result.flagged_claims == []


def test_invented_acronym_flagged_and_supported_acronym_passes():
    flagged = _judge(
        "Customers can request a full refund within 30 days of purchase, "
        "as required by GDPR."
    )
    assert flagged.passed is False
    assert flagged.flagged_claims[0].kind == "invented_entity"
    assert "GDPR" in flagged.flagged_claims[0].reason

    supported = _judge(
        "Customers can request a full refund within 30 days of purchase, "
        "as required by GDPR.",
        evidence=[EVIDENCE[0] + " This policy follows GDPR requirements."],
    )
    assert supported.passed is True


def test_partial_entity_name_is_not_supported():
    # Evidence mentioning "Acme" alone does not support "Acme Corp".
    result = _judge(
        "Customers can request a full refund within 30 days of purchase "
        "from Acme Corp.",
        evidence=[EVIDENCE[0] + " Sold by Acme."],
    )
    assert result.passed is False
    assert "Acme Corp" in result.flagged_claims[0].reason


def test_number_and_entity_both_named_in_one_flag():
    result = _judge(
        "Customers can request a full refund within 90 days of purchase "
        "through AcmePay."
    )
    assert result.passed is False
    assert len(result.flagged_claims) == 1
    reason = result.flagged_claims[0].reason
    assert "90" in reason and "AcmePay" in reason


def test_metrics_break_down_invented_entity_failures():
    client = TestClient(create_app(seed=False))
    trace = client.post("/traces", json={
        "agent_name": "document-qa-agent",
        "input": "What is the refund policy?",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": (
            "Customers can request a full refund within 30 days of "
            "purchase through AcmePay."
        ),
        "evidence_chunks": EVIDENCE,
    })
    client.post(f"/traces/{trace['id']}/judge")
    metrics = client.get("/metrics").json()
    assert metrics["failure_types"]["invented_entity"] == 1
    assert metrics["failure_types"]["unsupported_claim"] == 1
