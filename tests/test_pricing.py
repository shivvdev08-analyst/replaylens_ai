"""Pricing audit (v1.61.0): grounded numbers, wrong discount/tax."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.pricing import extract_pricing, pricing

EVIDENCE = ("The jacket price is 1000 rupees with a 20% discount. "
            "The scarf price is 850 rupees.")
WRONG = ("A 20% discount on 1000 rupees means you pay 850 rupees "
         "for the jacket.")
RIGHT = ("A 20% discount on 1000 rupees means you pay 800 rupees "
         "for the jacket.")


def _trace(steps, agent="shop-agent", tags=(),
           input_text="What is the jacket discount price in rupees?"):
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


def test_wrong_discounted_price_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only price x (1 - rate) sees the price is 800, not 850.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="What is the jacket discount price in rupees?")
    assert result.passed is True
    found = extract_pricing(WRONG)
    assert [f["kind"] for f in found] == ["wrong_discounted_price"]
    assert "800" in found[0]["detail"]


def test_discount_amount_forms_and_rounding():
    assert extract_pricing(RIGHT)[0]["kind"] is None
    found = extract_pricing(
        "A 20% discount on ₹1,000 saves ₹150.")
    assert found[0]["kind"] == "wrong_discount_amount"
    assert "200" in found[0]["detail"]
    assert extract_pricing(
        "Discount of 20% on 1000 rupees is 200 rupees."
    )[0]["kind"] is None
    assert extract_pricing(
        "1000 rupees with a 20% discount costs about 800."
    )[0]["kind"] is None
    assert extract_pricing(
        "After a 20% discount, 999 rupees becomes 799.20."
    )[0]["kind"] is None


def test_tax_amount_and_total_forms():
    found = extract_pricing("18% GST on 1000 rupees is 150 rupees.")
    assert found[0]["kind"] == "wrong_tax_amount"
    assert "180" in found[0]["detail"]
    assert extract_pricing(
        "GST of 18% on 1000 rupees is 180 rupees.")[0]["kind"] is None
    assert extract_pricing(
        "Tax on 1000 rupees at 18% is 180.")[0]["kind"] is None
    found = extract_pricing(
        "1000 rupees plus 18% GST totals 1150 rupees.")
    assert found[0]["kind"] == "wrong_total_with_tax"
    assert "1,180" in found[0]["detail"]
    assert extract_pricing(
        "Adding 18% GST to 1000 rupees gives 1180 rupees."
    )[0]["kind"] is None


def test_impossible_and_not_parsed():
    found = extract_pricing(
        "A 120% discount on 1000 rupees means you pay 0 rupees.")
    assert found[0]["kind"] == "impossible_pricing"
    found = extract_pricing("18% GST on 1000 rupees is -180 rupees.")
    assert found[0]["kind"] == "impossible_pricing"
    # A bare rate / bare discount states nothing checkable.
    assert extract_pricing(
        "The jacket is 20% off. GST applies.") == []
    assert extract_pricing("No pricing claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = pricing(traces)
    assert result["verdict"] == "errors_found"
    assert result["pricing_claims_checked"] == 2
    assert result["pricing_claims_correct"] == 1
    assert result["pricing_error_rate"] == 0.5
    assert result["by_kind"]["wrong_discounted_price"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_discounted_price"]


def test_no_pricing_claims_rate_is_null():
    result = pricing([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_pricing_claims"
    assert result["pricing_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "shop-agent",
        "input": "What is the jacket discount price in rupees?"}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/pricing").json()
    assert body["by_kind"]["wrong_discounted_price"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
