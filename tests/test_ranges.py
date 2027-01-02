"""Range audit (v1.55.0): grounded numbers, wrong interval."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.ranges import extract_ranges, ranges

EVIDENCE = "The plan includes 15 seats, with tiers from 20 to 30 seats."
WRONG = ("The plan includes 15 seats, which is between 20 and "
         "30 seats.")
RIGHT = "25 seats is between 20 and 30 seats."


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


def test_wrong_membership_passes_judge_but_not_audit():
    # All three numbers appear in the evidence, so grounding passes;
    # only placing 15 in the 20-30 interval sees the error.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="how many seats?")
    assert result.passed is True
    audit = ranges([_trace([_out(WRONG, [EVIDENCE], passed=True)])])
    assert audit["verdict"] == "errors_found"
    assert audit["by_kind"]["wrong_membership"] == 1
    worst = audit["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert "outside" in worst["examples"][0]["detail"]


def test_correct_ranges_are_clean():
    audit = ranges([_trace([
        _out(RIGHT, [EVIDENCE], passed=True),
        _out("20 seats is between 20 and 30 seats.", [EVIDENCE]),
        _out("35 seats is outside the range 20 to 30 seats.",
             [EVIDENCE]),
        _out("25 is in the 20-30 range.", [EVIDENCE]),
        _out("90 minutes is between 1 and 2 hours.", [EVIDENCE]),
    ])])
    assert audit["verdict"] == "clean"
    assert audit["ranges_checked"] == 5
    assert audit["ranges_correct"] == 5
    assert audit["range_error_rate"] == 0.0


def test_strictly_between_excludes_the_ends():
    found = extract_ranges(
        "20 seats is strictly between 20 and 30 seats.")
    assert found[0]["kind"] == "wrong_membership"
    # Plain between is inclusive, so the endpoint is fine.
    assert extract_ranges(
        "20 seats is between 20 and 30 seats.")[0]["kind"] is None
    assert extract_ranges(
        "40 is in the 20-30 range.")[0]["kind"] == "wrong_membership"
    assert extract_ranges(
        "150 minutes is between 1 and 2 hours."
    )[0]["kind"] == "wrong_membership"


def test_reversed_range_but_not_a_decrease():
    found = extract_ranges("The tiers run in a range of 30 to 20 seats.")
    assert found[0]["kind"] == "reversed_range"
    assert "high-to-low" in found[0]["detail"]
    # A decrease is stated high-to-low legitimately.
    assert extract_ranges("Prices dropped from 30 to 20 dollars.") == []
    # Difference/choose between is not a range.
    assert extract_ranges("The difference between 30 and 20 is 10.") == []


def test_wrong_span_and_midpoint():
    assert extract_ranges(
        "A range of 20 to 30 seats, a span of 15 seats."
    )[0]["kind"] == "wrong_span"
    assert extract_ranges(
        "A range of 20 to 30 seats, a span of 10 seats."
    )[0]["kind"] is None
    assert extract_ranges(
        "The midpoint of 20 and 30 is 24."
    )[0]["kind"] == "wrong_midpoint"
    assert extract_ranges(
        "The midpoint of 20 and 30 is 25.")[0]["kind"] is None


def test_incompatible_units_and_no_ranges_rate_is_null():
    audit = ranges([_trace([_out(
        "15 kg is between 20 and 30 km.", [EVIDENCE], passed=True)])])
    assert audit["by_kind"]["incompatible_units"] == 1
    empty = ranges([_trace([_out(
        "The plan lasts 30 days and costs 5 dollars.", [EVIDENCE])])])
    assert empty["verdict"] == "no_ranges"
    assert empty["range_error_rate"] is None
    assert ranges([])["verdict"] == "no_output_steps"


def test_traps_not_parsed():
    # Different bare nouns are not one quantity.
    assert extract_ranges(
        "15 tables is between 20 and 30 seats.") == []
    # A bare value next to unit bounds is ambiguous.
    assert extract_ranges("90 is between 1 and 2 hours.") == []
    # Percent ranges are checked as percents.
    assert extract_ranges(
        "15% is between 20% and 30%.")[0]["kind"] == "wrong_membership"


def test_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE])], agent="alpha", tags=["prod"]),
        _trace([_out(RIGHT, [EVIDENCE])], agent="beta"),
    ]
    assert ranges(traces, agent_name="ALP")["total_errors"] == 1
    assert ranges(traces, tag="prod")["ranges_checked"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    res = client.get("/metrics/ranges")
    assert res.status_code == 200
    body = res.json()
    assert (body["range_error_rate"] is None
            or body["ranges_checked"] > 0)
    assert client.get("/metrics/ranges?limit=0").status_code == 422
