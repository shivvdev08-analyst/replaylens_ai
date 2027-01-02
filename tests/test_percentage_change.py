"""Percentage-change audit: grounded numbers, wrong base."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.percentage_change import (extract_percentage_change,
                                   percentage_change)

EVIDENCE = ("Revenue was 80 last year and 100 this year. "
            "A 20% figure was reported for costs.")
WRONG = "Revenue grew from 80 to 100, a 20% increase."
RIGHT = "Revenue grew from 80 to 100, a 25% increase."


def _trace(steps, agent="revenue-agent", tags=(),
           input_text="How did revenue change?"):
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


def test_wrong_base_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only (new - old) / old sees the increase is 25%, not 20%.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="How did revenue change?")
    assert result.passed is True
    found = extract_percentage_change(WRONG)
    assert [f["kind"] for f in found] == ["wrong_percentage_change"]
    assert "25%" in found[0]["detail"]


def test_forms_and_rounding():
    assert extract_percentage_change(RIGHT)[0]["kind"] is None
    found = extract_percentage_change(
        "Sales increased by 20% from 80 to 100.")
    assert found[0]["kind"] == "wrong_percentage_change"
    assert extract_percentage_change(
        "A 25% increase, from $80 to $100, was reported."
    )[0]["kind"] is None
    assert extract_percentage_change(
        "120 is 50% more than 80.")[0]["kind"] is None
    found = extract_percentage_change("120 is 33% more than 80.")
    assert found[0]["kind"] == "wrong_percentage_change"
    assert "50%" in found[0]["detail"]
    assert extract_percentage_change(
        "80 is 20% less than 100.")[0]["kind"] is None
    # The mirror trap: 100 to 80 is a 20% decrease, not 25%.
    found = extract_percentage_change(
        "Costs fell from 100 to 80, a 25% decrease.")
    assert found[0]["kind"] == "wrong_percentage_change"
    assert "20%" in found[0]["detail"]
    # Rounding to the decimals shown is correct, not an error.
    assert extract_percentage_change(
        "From 3 to 4, a 33% increase.")[0]["kind"] is None
    assert extract_percentage_change(
        "From 3 to 4, about a 34% increase.")[0]["kind"] is None


def test_wrong_direction():
    found = extract_percentage_change(
        "Costs went from 100 to 80, a 20% increase.")
    assert found[0]["kind"] == "wrong_direction"
    assert "decrease" in found[0]["detail"]
    found = extract_percentage_change(
        "Users rose from 80 to 100, a 25% decrease.")
    assert found[0]["kind"] == "wrong_direction"


def test_impossible_and_not_parsed():
    found = extract_percentage_change(
        "Users grew from 0 to 50, a 5000% increase.")
    assert found[0]["kind"] == "impossible_percentage_change"
    found = extract_percentage_change(
        "Price dropped from 100 to 20, a 120% decrease.")
    assert found[0]["kind"] == "impossible_percentage_change"
    # A bare percent states no base and is not counted.
    assert extract_percentage_change(
        "Sales rose 20% this quarter.") == []
    assert extract_percentage_change("No change claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = percentage_change(traces)
    assert result["verdict"] == "errors_found"
    assert result["percentage_change_claims_checked"] == 2
    assert result["percentage_change_claims_correct"] == 1
    assert result["percentage_change_error_rate"] == 0.5
    assert result["by_kind"]["wrong_percentage_change"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_percentage_change"]


def test_no_percentage_change_claims_rate_is_null():
    result = percentage_change([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_percentage_change_claims"
    assert result["percentage_change_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "revenue-agent",
        "input": "How did revenue change?"
    }).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/percentage-change").json()
    assert body["by_kind"]["wrong_percentage_change"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
