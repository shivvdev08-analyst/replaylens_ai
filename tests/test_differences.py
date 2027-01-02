"""Difference audit (v1.55.0): grounded numbers, wrong gap."""
from fastapi.testclient import TestClient

from app import __version__
from app.differences import differences, extract_differences
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The hall has 100 seats and the annex has 60 seats. "
            "The trial lasts 30 days.")
WRONG = "The difference between 100 seats and 60 seats is 30 seats."
RIGHT = "The difference between 60 seats and 100 seats is 40 seats."


def _trace(steps, agent="rag-agent", tags=(), input_text="seats?"):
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


def test_wrong_difference_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only subtracting sees 100 - 60 is 40, not 30.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="how many more seats?")
    assert result.passed is True
    found = extract_differences(WRONG)
    assert [f["kind"] for f in found] == ["wrong_difference"]
    assert "40 seats" in found[0]["detail"]


def test_between_is_absolute_and_gap_of_form():
    assert extract_differences(RIGHT)[0]["kind"] is None
    found = extract_differences(
        "A gap of 30 seats between 100 seats and 60 seats.")
    assert found[0]["kind"] == "wrong_difference"


def test_excess_and_shortfall_direction_counts():
    assert extract_differences(
        "100 seats is 40 seats more than 60 seats.")[0]["kind"] is None
    assert extract_differences(
        "60 seats is 40 seats fewer than 100 seats.")[0]["kind"] is None
    # Right magnitude, reversed direction: still wrong.
    found = extract_differences(
        "60 seats is 40 seats more than 100 seats.")
    assert found[0]["kind"] == "wrong_excess"
    assert "reversed" in found[0]["detail"]
    found = extract_differences(
        "100 seats is 40 seats fewer than 60 seats.")
    assert found[0]["kind"] == "wrong_shortfall"


def test_exceeds_and_falls_short_with_units():
    assert extract_differences(
        "120 minutes exceeds 1 hour by 60 minutes.")[0]["kind"] is None
    found = extract_differences(
        "30 minutes falls short of 1 hour by 20 minutes.")
    assert found[0]["kind"] == "wrong_shortfall"
    assert "30 minutes" in found[0]["detail"]
    assert extract_differences(
        "The difference between 2 hours and 90 minutes is "
        "30 minutes.")[0]["kind"] is None


def test_percent_and_percentage_points():
    assert extract_differences(
        "The difference between 50% and 30% is 20 percentage "
        "points.")[0]["kind"] is None
    found = extract_differences(
        "The difference between 50% and 30% is 25%.")
    assert found[0]["kind"] == "wrong_difference"


def test_incompatible_units():
    found = extract_differences(
        "The difference between 5 kg and 10 km is 5 kg.")
    assert found[0]["kind"] == "incompatible_units"


def test_rounding_and_approx_tolerance():
    assert extract_differences(
        "The difference between 100 and 60 is about 42.")[0]["kind"] \
        is None
    assert extract_differences(
        "The difference between 100 and 60 is 42.")[0]["kind"] \
        == "wrong_difference"


def test_traps_not_parsed():
    # No sides stated: nothing to recompute against.
    assert extract_differences("30 seats more than before.") == []
    # Bare gap next to unit sides is ambiguous.
    assert extract_differences(
        "The difference between 2 hours and 90 minutes is 30.") == []
    # Different bare nouns are not one quantity.
    assert extract_differences(
        "The difference between 100 seats and 60 tables is "
        "40 seats.") == []


def test_no_differences_rate_is_null():
    empty = differences([_trace([_out(
        "The plan lasts 30 days and costs 5 dollars.", [EVIDENCE])])])
    assert empty["verdict"] == "no_differences"
    assert empty["difference_error_rate"] is None
    assert differences([])["verdict"] == "no_output_steps"


def test_filters_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)], agent="alpha",
               tags=["prod"]),
        _trace([_out(RIGHT, [EVIDENCE])], agent="beta"),
    ]
    assert differences(traces, agent_name="ALP")["total_errors"] == 1
    assert differences(traces, tag="prod")["differences_checked"] == 1
    body = differences(traces)
    assert body["differences_correct"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
    assert body["by_kind"]["wrong_difference"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    res = client.get("/metrics/differences")
    assert res.status_code == 200
    body = res.json()
    assert (body["difference_error_rate"] is None
            or body["differences_checked"] > 0)
    assert client.get("/metrics/differences?limit=0").status_code == 422
