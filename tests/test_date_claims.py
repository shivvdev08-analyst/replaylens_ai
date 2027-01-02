"""Date-claims audit (v1.55.0): grounded dates, wrong calendar."""
from fastapi.testclient import TestClient

from app import __version__
from app.date_claims import date_claims, scan_output
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = "The drive date for candidates is 18 December 2026."
ANSWER = "Thursday, 18 December 2026 is the drive date for candidates."


def _trace(steps, agent="rag-agent", tags=(), input_text="when?"):
    trace = Trace(agent_name=agent, input=input_text, tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type, content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed, groundedness_score=1.0)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def test_wrong_weekday_passes_judge_when_date_is_grounded():
    # 18 December 2026 is a Friday. The date is in the evidence, so
    # the judge passes it; only consulting a calendar sees Thursday
    # is wrong.
    step = Step(trace_id="t", type=StepType.output, content=ANSWER,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="when is the drive?")
    assert result.passed is True
    audit = date_claims([_trace([_out(ANSWER, [EVIDENCE], passed=True)])])
    assert audit["verdict"] == "errors_found"
    assert audit["by_kind"]["weekday_mismatch"] == 1
    worst = audit["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["examples"][0]["claimed"] == "Thursday"
    assert worst["examples"][0]["expected"] == "Friday"


def test_correct_claims_counted_and_no_claims_rate_is_null():
    audit = date_claims([_trace([_out(
        "Friday, 18 December 2026 is the drive date.")])])
    assert audit["verdict"] == "clean"
    assert audit["claims_checked"] == 1
    assert audit["claims_correct"] == 1
    assert audit["claim_error_rate"] == 0.0
    # A bare valid date states nothing to recompute: no claim, and
    # the rate is null rather than a fabricated perfect score.
    empty = date_claims([_trace([_out(
        "The drive is on 18 December 2026.")])])
    assert empty["verdict"] == "no_date_claims"
    assert empty["claim_error_rate"] is None
    none = date_claims([_trace([(StepType.prompt, ANSWER, (), None)])])
    assert none["verdict"] == "no_output_steps"


def test_weekday_before_and_after_all_date_forms():
    assert scan_output("Friday 18 Dec 2026") == (1, [])
    assert scan_output("18 December 2026 (Thursday)")[1][0]["kind"] == \
        "weekday_mismatch"
    assert scan_output("December 18, 2026, a Friday") == (1, [])
    assert scan_output("Thursday, 2026-12-18")[1][0]["expected"] == \
        "Friday"
    assert scan_output("Fri, 18th December 2026") == (1, [])


def test_invalid_dates_including_leap_years():
    wrong = scan_output("The deadline is 31 February 2026.")[1]
    assert wrong[0]["kind"] == "invalid_date"
    assert "28 days" in wrong[0]["detail"]
    assert scan_output("29 February 2028") == (0, [])  # leap year
    assert scan_output("29 February 2026")[1][0]["kind"] == \
        "invalid_date"
    assert scan_output("dated 2026-02-30")[1][0]["kind"] == \
        "invalid_date"
    assert scan_output("31 April 2026")[1]
    assert scan_output("30 April 2026") == (0, [])


def test_date_offsets_days_and_weeks_both_directions():
    assert scan_output(
        "30 days after 1 January 2026 is 31 January 2026") == (1, [])
    wrong = scan_output(
        "30 days after 1 January 2026 is 15 February 2026")[1]
    assert wrong[0]["kind"] == "wrong_date_offset"
    assert wrong[0]["expected"] == "31 January 2026"
    assert scan_output(
        "2 weeks before 31 January 2026 is 17 January 2026") == (1, [])
    assert scan_output(
        "7 days from 18 December 2026 is 24 December 2026")[1]


def test_durations_elapsed_and_inclusive_both_accepted():
    assert scan_output(
        "From 1 January 2026 to 31 January 2026 is 30 days") == (1, [])
    # Inclusive count (both endpoints) is also real usage.
    assert scan_output(
        "From 1 January 2026 to 31 January 2026 is 31 days") == (1, [])
    wrong = scan_output(
        "From 1 January 2026 to 31 January 2026 is 45 days")[1]
    assert wrong[0]["kind"] == "wrong_duration"
    assert wrong[0]["expected"] == "30 days"
    assert scan_output(
        "45 days between 1 January 2026 and 31 January 2026")[1]
    assert scan_output(
        "From 1 January 2026 to 29 January 2026 is 4 weeks") == (1, [])


def test_uncheckable_and_ambiguous_forms_ignored():
    # No year: weekday/leap cannot be checked.
    assert scan_output("Thursday, 18 December is the drive") == (0, [])
    # Ambiguous numeric locale forms are not guessed at.
    assert scan_output("Drive on 12/18/2026") == (0, [])
    # A weekday nowhere near a date is not a claim about that date.
    assert scan_output(
        "Meet on Monday. The report dated 18 December 2026 is "
        "ready.") == (0, [])
    assert scan_output("The refund window is 30 days") == (0, [])


def test_agent_tag_filters_and_worst_first():
    audit = date_claims([
        _trace([_out("Thursday, 18 December 2026 and "
                     "31 February 2026")],
               agent="bad-agent", tags=["prod"]),
        _trace([_out("Friday, 18 December 2026")], agent="good-agent"),
    ])
    assert audit["claims_checked"] == 3
    assert audit["total_errors"] == 2
    assert audit["by_agent"][0]["agent_name"] == "bad-agent"
    assert audit["by_agent"][0]["claim_error_rate"] == 1.0
    assert audit["worst_steps"][0]["error_count"] == 2
    only = date_claims([
        _trace([_out(ANSWER)], agent="bad-agent", tags=["prod"]),
        _trace([_out(ANSWER)], agent="other"),
    ], tag="prod")
    assert only["total_traces"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app())
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "when is the drive?"}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": ANSWER,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{trace['id']}/judge")
    body = client.get("/metrics/date-claims").json()
    assert body["verdict"] == "errors_found"
    assert body["worst_steps"][0]["judge_passed"] is True
    assert body["worst_steps"][0]["examples"][0]["expected"] == "Friday"
