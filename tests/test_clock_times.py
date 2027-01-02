"""Clock-time audit (v1.61.0): grounded times, wrong clock maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.clock_times import clock_times, extract_clock_times
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The workshop runs from 9:30 am to 11:15 am. There is a "
            "2 hour setup and a 15 minute break. The talk lasts "
            "90 minutes. Session 1 starts at 14:30 and ends at "
            "3:30 pm.")
WRONG = ("The workshop from 9:30 am to 11:15 am lasts "
         "2 hours 15 minutes.")
RIGHT = ("The workshop from 9:30 am to 11:15 am lasts "
         "1 hour 45 minutes.")


def _trace(steps, agent="rag-agent", tags=(), input_text="when?"):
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


def test_wrong_duration_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only clock arithmetic sees 9:30 to 11:15 is 1h45, not 2h15.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="when is the workshop?")
    assert result.passed is True
    found = extract_clock_times(WRONG)
    assert [f["kind"] for f in found] == ["wrong_duration"]
    assert "1 hour 45 minutes" in found[0]["detail"]


def test_duration_forms_and_overnight():
    assert extract_clock_times(RIGHT)[0]["kind"] is None
    assert extract_clock_times(
        "From 9:30 am to 11:15 am is 105 minutes."
    )[0]["kind"] is None
    # Overnight spans wrap past midnight.
    assert extract_clock_times(
        "From 11:00 pm to 1:00 am lasts 2 hours."
    )[0]["kind"] is None
    assert extract_clock_times(
        "From 23:00 to 01:00 is 120 minutes."
    )[0]["kind"] is None
    found = extract_clock_times(
        "From 11:00 pm to 1:00 am lasts 3 hours.")
    assert found[0]["kind"] == "wrong_duration"


def test_end_and_start_time_forms():
    found = extract_clock_times(
        "The workshop starts at 9:30 am, lasts 90 minutes, "
        "and ends at 11:15 am.")
    assert found[0]["kind"] == "wrong_end_time"
    assert "11:00 am" in found[0]["detail"]
    assert extract_clock_times(
        "Starts at 9:30 am for 90 minutes and ends at 11:00 am."
    )[0]["kind"] is None
    found = extract_clock_times(
        "90 minutes after 9:30 am is 11:15 am.")
    assert found[0]["kind"] == "wrong_end_time"
    found = extract_clock_times(
        "90 minutes before 11:15 am is 9:30 am.")
    assert found[0]["kind"] == "wrong_start_time"
    assert "9:45 am" in found[0]["detail"]


def test_clock_conversion_forms():
    found = extract_clock_times("14:30 is 3:30 pm.")
    assert found[0]["kind"] == "wrong_clock_conversion"
    assert "2:30 pm" in found[0]["detail"]
    assert extract_clock_times(
        "2:30 pm is 14:30.")[0]["kind"] is None
    assert extract_clock_times(
        "12:00 am is 00:00.")[0]["kind"] is None
    found = extract_clock_times("2:30 pm is 15:30.")
    assert found[0]["kind"] == "wrong_clock_conversion"


def test_invalid_and_not_parsed():
    found = extract_clock_times("Doors open at 13:30 pm.")
    assert found[0]["kind"] == "invalid_time"
    found = extract_clock_times(
        "From 9:75 am to 11:15 am lasts 1 hour.")
    assert found[0]["kind"] == "invalid_time"
    # Bare time, ratio and one-meridiem duration state nothing
    # checkable without guessing the half-day.
    assert extract_clock_times("The meeting is at 9:30.") == []
    assert extract_clock_times(
        "The ratio of 30 boys to 10 girls is 2:1.") == []
    assert extract_clock_times(
        "From 9:30 to 11:15 am lasts 1 hour 45 minutes.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("No clock claim here.")], agent="quiet-agent"),
    ]
    result = clock_times(traces)
    assert result["verdict"] == "errors_found"
    assert result["clock_times_checked"] == 2
    assert result["clock_times_correct"] == 1
    assert result["clock_time_error_rate"] == 0.5
    assert result["by_kind"]["wrong_duration"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_duration"]


def test_no_clock_times_rate_is_null():
    result = clock_times([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_clock_times"
    assert result["clock_time_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "when?"}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/clock-times").json()
    assert body["by_kind"]["wrong_duration"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
