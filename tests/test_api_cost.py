"""LLM API-cost audit: grounded, wrong pricing."""
from fastapi.testclient import TestClient

from app import __version__
from app.api_cost import api_cost, extract_api_cost
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# 4,000 * $2.50/1M + 500 * $10/1M = $0.01 + $0.005 = $0.015.
# $15 reads the per-1M price as per-1K: a 1,000x error.
BASE = ("At an input price of $2.50 per 1M tokens and an "
        "output price of $10 per 1M tokens, with 4,000 "
        "input tokens and 500 output tokens, ")
EVIDENCE = BASE + "the cost per request is $15."
WRONG = EVIDENCE
RIGHT = BASE + "the cost per request is $0.015."
REQUEST = "What is the cost per request in dollars?"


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
    return [f["kind"] for f in extract_api_cost(text)]


def test_grounded_value_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_api_cost(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_cost_per_request"]
    assert "0.015 dollars" in found[0]["detail"]
    assert "1,000x" in found[0]["detail"]


def test_cost_per_request_traps():
    assert _kinds(RIGHT) == [None]
    assert _kinds(BASE + "the cost per request is "
                  "1.5 cents.") == [None]
    # Swapped prices: 4,000*$10/1M + 500*$2.50/1M.
    found = extract_api_cost(
        BASE + "the cost per request is $0.04125.")
    assert found[0]["kind"] == "wrong_cost_per_request"
    assert "swapped" in found[0]["detail"]
    # Input side alone.
    found = extract_api_cost(
        BASE + "the cost per request is $0.010.")
    assert found[0]["kind"] == "wrong_cost_per_request"
    assert "input side alone" in found[0]["detail"]
    # Same prices stated per 1K give the same cost.
    assert _kinds(
        "Input tokens cost $0.0025 per 1K tokens and "
        "output tokens cost $0.01 per 1K tokens, with "
        "4,000 input tokens and 500 output tokens, the "
        "cost per request is $0.015.") == [None]


def test_side_costs():
    assert _kinds(BASE + "the input cost is $0.010 and "
                  "the output cost is $0.005.") == \
        [None, None]
    found = extract_api_cost(
        BASE + "the output cost is $0.010.")
    assert found[0]["kind"] == "wrong_output_cost"
    assert "input side" in found[0]["detail"]


def test_daily_and_monthly_cost():
    base = BASE + "at 10,000 requests per day "
    assert _kinds(base + "the daily cost is $150.") \
        == [None]
    assert _kinds(base + "the monthly cost is $4,500.") \
        == [None]
    # A day quoted as a month.
    found = extract_api_cost(
        base + "the monthly cost is $150.")
    assert found[0]["kind"] == "wrong_monthly_cost"
    assert "one day" in found[0]["detail"]
    # Requests per day forgotten: $0.015 * 30.
    found = extract_api_cost(
        base + "the monthly cost is $0.45.")
    assert found[0]["kind"] == "wrong_monthly_cost"
    assert "requests per day were never" in \
        found[0]["detail"]


def test_max_requests_in_budget():
    base = BASE + "with a budget of $150, "
    assert _kinds(base + "the maximum requests is "
                  "10,000.") == [None]
    # Fewer fits too; only overstated is flagged.
    assert _kinds(base + "the maximum requests is "
                  "9,000.") == [None]
    # Sized on the input side alone: 150 / 0.01.
    found = extract_api_cost(
        base + "the maximum requests is 15,000.")
    assert found[0]["kind"] == "wrong_max_requests"
    assert "input side alone" in found[0]["detail"]


def test_requests_per_dollar():
    assert _kinds(BASE + "that is about 66.7 requests "
                  "per dollar.") == [None]
    found = extract_api_cost(
        BASE + "that is 0.015 requests per dollar.")
    assert found[0]["kind"] == "wrong_requests_per_dollar"
    assert "reciprocal" in found[0]["detail"]


def test_unrelated_money_not_flagged():
    assert _kinds(
        "The shirt costs $15 per month on the plan.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_invalid_configuration():
    found = extract_api_cost(
        "At an input price of $0 per 1M tokens and an "
        "output price of $10 per 1M tokens, with 4,000 "
        "input tokens and 500 output tokens, the cost "
        "per request is $0.005.")
    assert found[0]["kind"] == "invalid_configuration"


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["cost"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = api_cost(traces)
    assert report["verdict"] == "errors_found"
    assert report["api_cost_claims_checked"] == 2
    assert report["api_cost_claims_correct"] == 1
    assert report["api_cost_error_rate"] == 0.5
    assert report["by_kind"]["wrong_cost_per_request"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert api_cost(traces, tag="cost")[
        "total_traces"] == 1
    empty = api_cost([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_api_cost_claims"
    assert empty["api_cost_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/api-cost").json()
        assert "api_cost_claims_checked" in body
        assert "wrong_cost_per_request" in body["by_kind"]
