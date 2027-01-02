"""Geometry audit: grounded numbers, wrong area/perimeter."""
from fastapi.testclient import TestClient

from app import __version__
from app.geometry import extract_geometry, geometry
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The room is 5 metres by 4 metres. "
            "The rug covers 25 square metres.")
WRONG = ("A rectangle 5 metres by 4 metres has an area of "
         "25 square metres for the room.")
RIGHT = ("A rectangle 5 metres by 4 metres has an area of "
         "20 square metres for the room.")


def _trace(steps, agent="room-agent", tags=(),
           input_text="What is the area of the room in square metres?"):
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


def test_wrong_area_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only length x width sees the area is 20, not 25.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="What is the area of the room in square metres?")
    assert result.passed is True
    found = extract_geometry(WRONG)
    assert [f["kind"] for f in found] == ["wrong_area"]
    assert "20" in found[0]["detail"]


def test_rectangle_square_and_unit_conversion():
    assert extract_geometry(RIGHT)[0]["kind"] is None
    assert extract_geometry(
        "The perimeter of a rectangle 5 by 4 metres is 18 metres."
    )[0]["kind"] is None
    # Mixed units convert exactly (squared for area): 2 m x 50 cm = 1.
    found = extract_geometry(
        "A rectangle 2 metres by 50 centimetres has an area of "
        "100 square metres.")
    assert found[0]["kind"] == "wrong_area"
    assert "area is 1" in found[0]["detail"]
    assert extract_geometry(
        "A rectangle 2 metres by 50 centimetres has an area of "
        "1 square metre.")[0]["kind"] is None
    found = extract_geometry(
        "A square with side 6 cm has a perimeter of 20 cm.")
    assert found[0]["kind"] == "wrong_perimeter"
    assert "24" in found[0]["detail"]
    assert extract_geometry(
        "The area of a square with side 6 is 36.")[0]["kind"] is None


def test_triangle_and_circle_forms():
    found = extract_geometry(
        "A triangle with base 10 and height 6 has an area of 25.")
    assert found[0]["kind"] == "wrong_area"
    assert "30" in found[0]["detail"]
    assert extract_geometry(
        "A triangle with sides 3, 4 and 5 has a perimeter of 12."
    )[0]["kind"] is None
    found = extract_geometry(
        "A circle with radius 5 cm has an area of 75 square cm.")
    assert found[0]["kind"] == "wrong_area"
    assert "78.54" in found[0]["detail"]
    assert extract_geometry(
        "A circle with radius 5 has a circumference of about 31.4."
    )[0]["kind"] is None
    assert extract_geometry(
        "The circumference of a circle with diameter 10 is 31.42."
    )[0]["kind"] is None
    found = extract_geometry(
        "A circle with radius 5 has a circumference of 30.")
    assert found[0]["kind"] == "wrong_circumference"


def test_impossible_and_not_parsed():
    found = extract_geometry(
        "A triangle with sides 2, 3 and 10 has a perimeter of 15.")
    assert found[0]["kind"] == "impossible_geometry"
    found = extract_geometry(
        "A rectangle 5 by 4 has an area of -20.")
    assert found[0]["kind"] == "impossible_geometry"
    # Bare dimensions state nothing checkable.
    assert extract_geometry("The room is 5 by 4 metres.") == []
    assert extract_geometry("No geometry claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = geometry(traces)
    assert result["verdict"] == "errors_found"
    assert result["geometry_claims_checked"] == 2
    assert result["geometry_claims_correct"] == 1
    assert result["geometry_error_rate"] == 0.5
    assert result["by_kind"]["wrong_area"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_area"]


def test_no_geometry_claims_rate_is_null():
    result = geometry([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_geometry_claims"
    assert result["geometry_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "room-agent",
        "input": "What is the area of the room in square metres?"
    }).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/geometry").json()
    assert body["by_kind"]["wrong_area"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
