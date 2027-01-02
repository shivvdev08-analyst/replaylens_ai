"""Profit/loss audit: grounded prices, wrong profit maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.profit_loss import extract_profit_loss, profit_loss

EVIDENCE = ("The item cost 800 rupees and sold for 1000 rupees. "
            "A 20% figure was reported.")
WRONG = ("Bought for 800 rupees and sold for 1000 rupees, so the "
         "profit is 20%.")
RIGHT = ("Bought for 800 rupees and sold for 1000 rupees, so the "
         "profit is 25%.")


def _trace(steps, agent="shop-agent", tags=(),
           input_text="What is the profit?"):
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


def test_margin_confusion_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only the cost-price base sees the profit is 25%, not 20%
    # (20% is the margin, profit over selling price).
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="What is the profit?")
    assert result.passed is True
    found = extract_profit_loss(WRONG)
    assert [f["kind"] for f in found] == ["wrong_profit_percent"]
    assert "25%" in found[0]["detail"]


def test_forms_margin_markup_and_rounding():
    assert extract_profit_loss(RIGHT)[0]["kind"] is None
    # Margin and markup are different bases; both stated correctly.
    found = extract_profit_loss(
        "Bought for 800 and sold for 1000, a profit margin of 20% "
        "and a markup of 25%.")
    assert [f["kind"] for f in found] == [None, None]
    found = extract_profit_loss(
        "Bought for 800 and sold for 1000, a margin of 25%.")
    assert found[0]["kind"] == "wrong_margin"
    assert "20%" in found[0]["detail"]
    found = extract_profit_loss(
        "The cost price is 800 rupees and the selling price is "
        "1000 rupees, a profit of 250 rupees.")
    assert found[0]["kind"] == "wrong_profit_amount"
    assert "200" in found[0]["detail"]
    assert extract_profit_loss(
        "Bought for 1000 and sold for 800, a loss of 20%."
    )[0]["kind"] is None
    # Rounding to the decimals shown / "about" is not an error.
    assert extract_profit_loss(
        "Cost price 3, selling price 4, profit is 33%."
    )[0]["kind"] is None
    assert extract_profit_loss(
        "Bought for 800 and sold for 1000, about 24% profit."
    )[0]["kind"] is None


def test_wrong_direction():
    found = extract_profit_loss(
        "Bought for 1000 and sold for 800, a profit of 200 rupees.")
    assert found[0]["kind"] == "wrong_direction"
    assert "loss of 200" in found[0]["detail"]
    found = extract_profit_loss(
        "Bought for 800 and sold for 1000, a loss of 20%.")
    assert found[0]["kind"] == "wrong_direction"


def test_impossible_and_not_parsed():
    found = extract_profit_loss(
        "Bought for 800 and sold for 1000, a margin of 120%.")
    assert found[0]["kind"] == "impossible_profit_loss"
    found = extract_profit_loss(
        "Bought for 1000 and sold for 800, a loss of 120%.")
    assert found[0]["kind"] == "impossible_profit_loss"
    # A bare percent states no prices and is not counted.
    assert extract_profit_loss("The profit is 20%.") == []
    assert extract_profit_loss("No profit claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = profit_loss(traces)
    assert result["verdict"] == "errors_found"
    assert result["profit_loss_claims_checked"] == 2
    assert result["profit_loss_claims_correct"] == 1
    assert result["profit_loss_error_rate"] == 0.5
    assert result["by_kind"]["wrong_profit_percent"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_profit_percent"]


def test_no_profit_loss_claims_rate_is_null():
    result = profit_loss([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_profit_loss_claims"
    assert result["profit_loss_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "shop-agent",
        "input": "What is the profit?"
    }).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/profit-loss").json()
    assert body["by_kind"]["wrong_profit_percent"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
