"""Work-and-time audit: grounded times, wrong rates."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.work_time import extract_work_time, work_time

EVIDENCE = ("Asha can finish the work alone in 10 days and Ravi can "
            "finish the work alone in 15 days. A 5 day estimate "
            "was reported.")
WRONG = ("Asha can finish the work alone in 10 days and Ravi can "
         "finish the work alone in 15 days, so together they can "
         "finish the work in 5 days.")
RIGHT = ("Asha can finish the work alone in 10 days and Ravi can "
         "finish the work alone in 15 days, so together they can "
         "finish the work in 6 days.")


def _trace(steps, agent="planner-agent", tags=(),
           input_text="How long together?"):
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


def test_wrong_together_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only adding rates (1/10 + 1/15 = 1/6) sees 6 days, not 5.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="How long together?")
    assert result.passed is True
    found = extract_work_time(WRONG)
    assert [f["kind"] for f in found] == ["wrong_together_time"]
    assert "6 days" in found[0]["detail"]


def test_together_correct_units_and_rounding():
    assert extract_work_time(RIGHT)[0]["kind"] is None
    # Exact unit conversion: 12h + 12h alone = 6h = 0.25 days.
    assert extract_work_time(
        "Asha alone in 12 hours and Ravi alone in 12 hours, "
        "together in 0.25 days.")[0]["kind"] is None
    # Rounding to the decimals shown / "about" is not an error.
    assert extract_work_time(
        "Asha alone in 10 days and Ravi alone in 15 days, "
        "together in about 6.2 days.")[0]["kind"] is None


def test_efficiency_divides_time():
    # 25% more efficient divides by 1.25 (8 days); subtracting
    # 25% of 10 (7.5 days) is the classic trap.
    found = extract_work_time(
        "Asha is 25% more efficient than Ravi, who takes 10 days, "
        "so Asha takes 7.5 days.")
    assert found[0]["kind"] == "wrong_efficiency_time"
    assert "8 days" in found[0]["detail"]
    assert extract_work_time(
        "Asha is 25% more efficient than Ravi, who takes 10 days, "
        "so Asha takes 8 days.")[0]["kind"] is None
    assert extract_work_time(
        "Asha is 20% less efficient than Ravi, who takes 8 days, "
        "so Asha takes 10 days.")[0]["kind"] is None


def test_workers_inverse_proportion():
    found = extract_work_time(
        "10 workers can finish the work in 6 days, so 15 workers "
        "can finish it in 5 days.")
    assert found[0]["kind"] == "wrong_workers_time"
    assert "4 days" in found[0]["detail"]
    assert extract_work_time(
        "10 workers can finish in 6 days, so 15 workers can "
        "finish in 4 days.")[0]["kind"] is None


def test_work_done_and_remaining():
    found = extract_work_time(
        "Asha can finish alone in 10 days, so in 4 days she "
        "completes 50% of the work.")
    assert found[0]["kind"] == "wrong_work_done"
    assert "40%" in found[0]["detail"]
    assert extract_work_time(
        "Asha can finish alone in 10 days, so in 4 days 60% of "
        "the work remains.")[0]["kind"] is None
    found = extract_work_time(
        "Asha can finish alone in 10 days, so in 4 days 50% of "
        "the work remains.")
    assert found[0]["kind"] == "wrong_work_remaining"


def test_impossible_and_not_parsed():
    found = extract_work_time(
        "Asha alone in 10 days and Ravi alone in 15 days, "
        "together in 12 days.")
    assert found[0]["kind"] == "impossible_work_time"
    found = extract_work_time(
        "Asha can finish alone in 10 days, so in 4 days she "
        "completes 120% of the work.")
    assert found[0]["kind"] == "impossible_work_time"
    # A bare together time states no alone times: not counted.
    assert extract_work_time("Together they finish in 6 days.") == []
    assert extract_work_time("No work claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = work_time(traces)
    assert result["verdict"] == "errors_found"
    assert result["work_time_claims_checked"] == 2
    assert result["work_time_claims_correct"] == 1
    assert result["work_time_error_rate"] == 0.5
    assert result["by_kind"]["wrong_together_time"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_together_time"]


def test_no_work_time_claims_rate_is_null():
    result = work_time([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_work_time_claims"
    assert result["work_time_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "planner-agent",
        "input": "How long together?"
    }).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/work-time").json()
    assert body["by_kind"]["wrong_together_time"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
