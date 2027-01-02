"""Comparison audit (v1.55.0): grounded numbers, wrong comparison."""
from fastapi.testclient import TestClient

from app import __version__
from app.comparisons import comparisons, extract_comparisons
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = "The session lasts 2 hours and the break is 90 minutes."
WRONG = "The session lasts 2 hours, which is shorter than 90 minutes."
RIGHT = "The session lasts 2 hours, which is longer than 90 minutes."


def _trace(steps, agent="rag-agent", tags=(), input_text="session?"):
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


def test_wrong_comparison_passes_judge_but_not_audit():
    # Both numbers appear in the evidence, so grounding passes; only
    # comparing 2 hours with 90 minutes sees the error.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="how long is the session?")
    assert result.passed is True
    audit = comparisons(
        [_trace([_out(WRONG, [EVIDENCE], passed=True)])])
    assert audit["verdict"] == "errors_found"
    assert audit["by_kind"]["wrong_comparison"] == 1
    worst = audit["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert "more than" in worst["examples"][0]["detail"]


def test_correct_comparisons_are_clean():
    audit = comparisons([_trace([
        _out(RIGHT, [EVIDENCE], passed=True),
        _out("45 seats is more than 30 seats", [EVIDENCE]),
        _out("90 > 80 and 3 hours exceeds 120 minutes", [EVIDENCE]),
        _out("10 km is more than 5 miles", [EVIDENCE]),
    ])])
    assert audit["verdict"] == "clean"
    assert audit["comparisons_checked"] == 5
    assert audit["comparisons_correct"] == 5
    assert audit["comparison_error_rate"] == 0.0


def test_equal_quantities_claimed_strictly_more_is_wrong():
    found = extract_comparisons("30 days is longer than 720 hours.")
    assert found[0]["kind"] == "wrong_comparison"
    assert "equal to" in found[0]["detail"]
    # Negated strict comparison is at-most, so equality is fine.
    assert extract_comparisons(
        "10 km is not more than 10 km.")[0]["kind"] is None
    assert extract_comparisons("10 km >= 10 km")[0]["kind"] is None


def test_wrong_ratios():
    assert extract_comparisons(
        "60 seats is twice 25 seats.")[0]["kind"] == "wrong_ratio"
    assert extract_comparisons(
        "50 is 50% more than 40.")[0]["kind"] == "wrong_ratio"
    assert extract_comparisons(
        "50 is 25% more than 40.")[0]["kind"] is None
    assert extract_comparisons(
        "100 is half of 200.")[0]["kind"] is None
    assert extract_comparisons(
        "90 minutes is 1.5 times 60 minutes.")[0]["kind"] is None
    # Approximate marker widens tolerance.
    assert extract_comparisons(
        "100 is about twice 48.")[0]["kind"] is None


def test_incompatible_units_and_no_comparisons_rate_is_null():
    audit = comparisons([_trace([_out(
        "5 kg is more than 10 km.", [EVIDENCE], passed=True)])])
    assert audit["by_kind"]["incompatible_units"] == 1
    empty = comparisons([_trace([_out(
        "The plan lasts 30 days and costs 5 dollars.", [EVIDENCE])])])
    assert empty["verdict"] == "no_comparisons"
    assert empty["comparison_error_rate"] is None
    assert comparisons([])["verdict"] == "no_output_steps"


def test_traps_not_parsed():
    # No left-hand quantity: not a stated comparison.
    assert extract_comparisons(
        "Refunds within 30 days, more than enough time.") == []
    # Compound measure tail is not a comparison claim.
    assert extract_comparisons(
        "5 ft 10 in is longer than 5 ft.") == []
    # Different bare nouns are not one quantity.
    assert extract_comparisons(
        "60 seats is more than 25 tables.") == []
    # One bare side next to a unit side is ambiguous.
    assert extract_comparisons("2 hours is longer than 90.") == []


def test_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE])], agent="alpha", tags=["prod"]),
        _trace([_out(RIGHT, [EVIDENCE])], agent="beta"),
    ]
    assert comparisons(traces, agent_name="ALP")["total_errors"] == 1
    assert comparisons(traces, tag="prod")[
        "comparisons_checked"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    res = client.get("/metrics/comparisons")
    assert res.status_code == 200
    body = res.json()
    assert (body["comparison_error_rate"] is None
            or body["comparisons_checked"] > 0)
    assert client.get("/metrics/comparisons?limit=0").status_code == 422
