"""Aggregate audit (v1.55.0): grounded numbers, wrong summary."""
from fastapi.testclient import TestClient

from app import __version__
from app.aggregates import aggregates, extract_aggregates
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The scores are 10, 20 and 90 points and the class has "
            "30 students taking the test today.")
WRONG = "The average of the scores 10, 20 and 90 points is 30 points."
RIGHT = "The average of 10, 20 and 90 is 40."


def _trace(steps, agent="rag-agent", tags=(), input_text="scores?"):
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


def test_wrong_average_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only summarising the list sees 10/20/90 averages to 40.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="what is the average score?")
    assert result.passed is True
    audit = aggregates([_trace([_out(WRONG, [EVIDENCE], passed=True)])])
    assert audit["verdict"] == "errors_found"
    assert audit["by_kind"]["wrong_average"] == 1
    worst = audit["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert "40 points" in worst["examples"][0]["detail"]


def test_correct_aggregates_are_clean():
    audit = aggregates([_trace([
        _out(RIGHT, [EVIDENCE], passed=True),
        _out("The median of 10, 20, 30 and 90 is 25.", [EVIDENCE]),
        _out("The mode of 5, 5, 8 and 8 is 8.", [EVIDENCE]),
        _out("The total of 10, 20 and 90 is 120.", [EVIDENCE]),
        _out("The smallest of 10, 20 and 90 is 10.", [EVIDENCE]),
        _out("The average of 1 hour and 30 minutes is 45 minutes.",
             [EVIDENCE]),
    ])])
    assert audit["verdict"] == "clean"
    assert audit["aggregates_checked"] == 6
    assert audit["aggregates_correct"] == 6
    assert audit["aggregate_error_rate"] == 0.0


def test_each_wrong_kind():
    cases = [
        ("The median of 10, 20 and 90 is 30.", "wrong_median"),
        ("The mode of 5, 5, 8 and 9 is 8.", "wrong_mode"),
        ("The mode of 5, 8 and 9 is 5.", "wrong_mode"),
        ("The total of 10, 20 and 90 is 100.", "wrong_total"),
        ("The largest of 10, 20 and 90 is 20.", "wrong_maximum"),
        ("The minimum of 10, 20 and 90 is 20.", "wrong_minimum"),
        ("The average of 5 kg and 10 kg is 7 km.",
         "incompatible_units"),
    ]
    for text, kind in cases:
        found = extract_aggregates(text)
        assert len(found) == 1 and found[0]["kind"] == kind, text
    no_mode = extract_aggregates("The mode of 5, 8 and 9 is 5.")
    assert "no mode" in no_mode[0]["detail"]


def test_rounding_and_approx_tolerance():
    assert extract_aggregates(
        "The mean of 10, 20 and 70 is 33.33.")[0]["kind"] is None
    assert extract_aggregates(
        "The average of 10 and 20 is about 15.5.")[0]["kind"] is None
    assert extract_aggregates(
        "The average of 10 and 20 is 16.")[0]["kind"] == \
        "wrong_average"


def test_units_inherited_and_percent():
    assert extract_aggregates(
        "The average of 10, 20 and 90 minutes is 40 minutes."
    )[0]["kind"] is None
    assert extract_aggregates(
        "The average of 10%, 20% and 60% is 30%.")[0]["kind"] is None


def test_traps_not_parsed():
    # No list stated: nothing to recompute against.
    assert extract_aggregates("The average is 30.") == []
    # Bare claimed value next to a unit list is ambiguous.
    assert extract_aggregates(
        "The average of 10 minutes and 20 minutes is 15.") == []
    # Different bare nouns are not one quantity.
    assert extract_aggregates(
        "The average of 10 tables and 20 seats is 15.") == []


def test_no_aggregates_rate_is_null():
    empty = aggregates([_trace([_out(
        "The plan lasts 30 days and costs 5 dollars.", [EVIDENCE])])])
    assert empty["verdict"] == "no_aggregates"
    assert empty["aggregate_error_rate"] is None
    assert aggregates([])["verdict"] == "no_output_steps"


def test_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE])], agent="alpha",
               tags=["prod"]),
        _trace([_out(RIGHT, [EVIDENCE])], agent="beta"),
    ]
    assert aggregates(traces, agent_name="ALP")["total_errors"] == 1
    assert aggregates(traces, tag="prod")["aggregates_checked"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    res = client.get("/metrics/aggregates")
    assert res.status_code == 200
    body = res.json()
    assert (body["aggregate_error_rate"] is None
            or body["aggregates_checked"] > 0)
    assert client.get("/metrics/aggregates?limit=0").status_code == 422
