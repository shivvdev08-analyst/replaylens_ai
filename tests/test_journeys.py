"""Journey audit (v1.61.0): grounded numbers, wrong journey maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.journeys import extract_journeys, journeys
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("Travelling 120 km at 40 km/h. The break takes 2 hours.")
WRONG = "Travelling 120 km at 40 km/h takes 2 hours."
RIGHT = "Travelling 120 km at 40 km/h takes 3 hours."


def _trace(steps, agent="rag-agent", tags=(), input_text="how long?"):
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


def test_wrong_time_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only distance/speed sees 120 km at 40 km/h is 3 hours.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="how long?")
    assert result.passed is True
    found = extract_journeys(WRONG)
    assert [f["kind"] for f in found] == ["wrong_journey_time"]
    assert "3 hours" in found[0]["detail"]


def test_time_forms_units_and_rounding():
    assert extract_journeys(RIGHT)[0]["kind"] is None
    assert extract_journeys(
        "90 km at 60 km/h takes 90 minutes.")[0]["kind"] is None
    assert extract_journeys(
        "60 miles at 30 mph takes 2 hours.")[0]["kind"] is None
    assert extract_journeys(
        "100 km at 25 m/s takes 4000 seconds.")[0]["kind"] is None
    # Rounding to the decimals shown, and approx tolerance.
    assert extract_journeys(
        "100 km at 30 km/h takes 3.33 hours.")[0]["kind"] is None
    assert extract_journeys(
        "120 km at 40 km/h takes about 3 hours.")[0]["kind"] is None


def test_distance_and_speed_forms():
    found = extract_journeys(
        "At 40 km/h for 3 hours the bus covers 100 km.")
    assert found[0]["kind"] == "wrong_journey_distance"
    assert "120 km" in found[0]["detail"]
    assert extract_journeys(
        "40 km/h for 3 hours is 120 km.")[0]["kind"] is None
    found = extract_journeys("120 km in 3 hours is 30 km/h.")
    assert found[0]["kind"] == "wrong_journey_speed"
    assert "40 km/h" in found[0]["detail"]
    assert extract_journeys(
        "120 km in 3 hours is an average speed of 40 km/h."
    )[0]["kind"] is None


def test_impossible_and_not_parsed():
    found = extract_journeys("120 km at 0 km/h takes 2 hours.")
    assert found[0]["kind"] == "impossible_journey"
    found = extract_journeys("120 km in 0 hours is 40 km/h.")
    assert found[0]["kind"] == "impossible_journey"
    # Bare distance/speed state nothing checkable.
    assert extract_journeys(
        "The trip is 120 km. Drive at 40 km/h.") == []
    assert extract_journeys("No journey claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("No journey claim here.")], agent="quiet-agent"),
    ]
    result = journeys(traces)
    assert result["verdict"] == "errors_found"
    assert result["journeys_checked"] == 2
    assert result["journeys_correct"] == 1
    assert result["journey_error_rate"] == 0.5
    assert result["by_kind"]["wrong_journey_time"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_journey_time"]


def test_no_journeys_rate_is_null():
    result = journeys([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_journeys"
    assert result["journey_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "how long?"}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/journeys").json()
    assert body["by_kind"]["wrong_journey_time"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
