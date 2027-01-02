"""Unit-conversion audit (v1.55.0): grounded numbers, wrong units."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.unit_conversions import extract_conversions, unit_conversions

EVIDENCE = ("The trail is 10 km long and the signpost also mentions "
            "5 miles for the return route.")
WRONG = "The trail is 10 km, which is 5 miles."
RIGHT = "The trail is 10 km, which is 6.2 miles."


def _trace(steps, agent="rag-agent", tags=(), input_text="trail length?"):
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


def test_wrong_conversion_passes_judge_but_not_audit():
    # Both numbers appear in the evidence, so grounding passes; only
    # recomputing the conversion (10 km = 6.21 miles) sees the error.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="how long is the trail?")
    assert result.passed is True
    audit = unit_conversions(
        [_trace([_out(WRONG, [EVIDENCE], passed=True)])])
    assert audit["verdict"] == "errors_found"
    assert audit["by_kind"]["wrong_conversion"] == 1
    worst = audit["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["examples"][0]["expected"] == 6.2137
    assert worst["examples"][0]["claimed"] == 5.0


def test_correct_and_rounded_conversions_are_clean():
    audit = unit_conversions([_trace([
        _out(RIGHT, [EVIDENCE], passed=True),
        # Rounded to the integer shown: 6.21 -> 6 is honest.
        _out("10 km = 6 miles", [EVIDENCE], passed=True),
        _out("2 hours is 120 minutes", [EVIDENCE], passed=True),
        _out("10 km (6.2 miles) long", [EVIDENCE], passed=True),
    ])])
    assert audit["verdict"] == "clean"
    assert audit["conversions_checked"] == 4
    assert audit["conversions_correct"] == 4
    assert audit["conversion_error_rate"] == 0.0


def test_temperature_speed_and_precision():
    # Affine temperature, including the -40 crossover.
    assert extract_conversions("100 °C is 200 °F")[0]["kind"] == (
        "wrong_conversion")
    assert extract_conversions("-40 °C = -40 °F")[0]["kind"] is None
    assert extract_conversions(
        "0 °C is 273.15 kelvin")[0]["kind"] is None
    # Exact-looking speed claim is wrong; the same claim marked
    # approximate is within the widened tolerance.
    assert extract_conversions("60 mph = 100 km/h")[0]["kind"] == (
        "wrong_conversion")
    assert extract_conversions(
        "about 60 mph is 100 km/h")[0]["kind"] is None
    # One decimal place shown means one decimal place promised.
    assert extract_conversions("1 kg = 2.0 lb")[0]["kind"] == (
        "wrong_conversion")
    assert extract_conversions("1 kg = 2.2 lb")[0]["kind"] is None


def test_incompatible_units_and_no_conversions_rate_is_null():
    audit = unit_conversions(
        [_trace([_out("The bag is 5 kg, which is 10 km.",
                      [EVIDENCE], passed=True)])])
    assert audit["by_kind"]["incompatible_units"] == 1
    assert audit["worst_steps"][0]["examples"][0]["expected"] is None
    # No conversion stated: no denominator, rate null -- not 0.
    empty = unit_conversions([_trace([_out(
        "The plan lasts 30 days and costs 5 dollars.", [EVIDENCE])])])
    assert empty["verdict"] == "no_conversions"
    assert empty["conversion_error_rate"] is None
    assert unit_conversions([])["verdict"] == "no_output_steps"


def test_compound_measures_and_traps_not_parsed():
    # One quantity in two units is not a conversion claim.
    assert extract_conversions("He is 5 ft 10 in is 178 cm") == []
    assert extract_conversions("check in 5 minutes") == []
    assert extract_conversions("5 in stock, ships in 2 days") == []
    # Ranges and spelled-out numbers are out of scope.
    assert extract_conversions("10-12 km is 6-7 miles") == []


def test_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE])], agent="alpha", tags=["prod"]),
        _trace([_out(RIGHT, [EVIDENCE])], agent="beta"),
    ]
    assert unit_conversions(traces, agent_name="ALP")[
        "total_errors"] == 1
    assert unit_conversions(traces, tag="prod")[
        "conversions_checked"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    res = client.get("/metrics/unit-conversions")
    assert res.status_code == 200
    body = res.json()
    assert (body["conversion_error_rate"] is None
            or body["conversions_checked"] > 0)
    assert client.get(
        "/metrics/unit-conversions?limit=0").status_code == 422
