"""Arithmetic audit (v1.46.0): grounded numbers, wrong computation."""
from fastapi.testclient import TestClient

from app import __version__
from app.arithmetic import arithmetic, scan_output
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The plan includes 30 seats and 12 extra seats for the "
            "team. The trial lasts 45 days.")
ANSWER = ("The plan includes 30 seats and 12 extra seats, so "
          "30 + 12 = 45 seats in total for the team.")


def _trace(steps, agent="rag-agent", tags=(), input_text="seats?"):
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


def test_wrong_total_passes_judge_when_result_appears_in_evidence():
    # 45 is in the evidence (trial days), so the judge's number check
    # is satisfied -- but 30 + 12 is 42, which only recomputing sees.
    step = Step(trace_id="t", type=StepType.output, content=ANSWER,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="how many seats in total?")
    assert result.passed is True
    audit = arithmetic([_trace([_out(ANSWER, [EVIDENCE], passed=True)])])
    assert audit["verdict"] == "errors_found"
    assert audit["by_kind"]["wrong_expression"] == 1
    worst = audit["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["examples"][0]["claimed"] == "45"
    assert worst["examples"][0]["expected"] == "42"


def test_correct_claims_counted_and_no_claims_rate_is_null():
    audit = arithmetic([_trace([_out("30 + 12 = 42 seats.")])])
    assert audit["verdict"] == "clean"
    assert audit["claims_checked"] == 1
    assert audit["claims_correct"] == 1
    assert audit["claim_error_rate"] == 0.0
    empty = arithmetic([_trace([_out("The refund window is 30 days.")])])
    assert empty["verdict"] == "no_arithmetic_claims"
    assert empty["claim_error_rate"] is None
    none = arithmetic([_trace([(StepType.prompt, "30 + 12 = 45", (), None)])])
    assert none["verdict"] == "no_output_steps"


def test_precedence_rounding_percent_result_and_approximate():
    assert scan_output("2 + 3 * 4 = 20")[1][0]["expected"] == "14"
    assert scan_output("2 + 3 * 4 = 14") == (1, [])
    assert scan_output("1 / 3 = 0.33") == (1, [])
    assert scan_output("1 / 4 = 25%") == (1, [])
    assert scan_output("1 / 4 = 30%")[1][0]["expected"] == "25"
    assert scan_output("about 30 + 12 = 43 seats") == (1, [])
    assert scan_output("30 + 12 = 43 seats")[1]
    assert scan_output("₹1,000 + ₹500 = ₹1,500") == (1, [])
    assert scan_output("3 x 4 equals 13")[1][0]["expected"] == "12"


def test_percent_of_both_directions():
    assert scan_output("20% of 500 is 100") == (1, [])
    wrong = scan_output("20% of 500 is 120")[1]
    assert wrong[0]["kind"] == "wrong_percent_of"
    assert wrong[0]["expected"] == "100"
    assert scan_output("120 is 20% of 500")[1][0]["kind"] == \
        "wrong_percent_of"
    assert scan_output("100 is 20% of 500") == (1, [])


def test_percent_change_wrong_base_and_wrong_direction():
    assert scan_output(
        "Revenue grew from 100 to 150, a 50% increase") == (1, [])
    wrong = scan_output(
        "Revenue grew from 100 to 150, a 40% increase")[1]
    assert wrong[0]["kind"] == "wrong_percent_change"
    assert wrong[0]["expected"] == "50%"
    assert scan_output(
        "from 100 to 150 is a 40% increase")[1][0]["expected"] == "50%"
    # Right size, wrong direction word.
    assert scan_output(
        "Sales increased from 200 to 150, a 25% increase")[1]
    assert scan_output(
        "Sales fell from 200 to 150, a 25% decrease") == (1, [])


def test_parts_total_and_percent_shares():
    assert scan_output("30, 40 and 20 add up to 90") == (1, [])
    wrong = scan_output("30, 40 and 20 add up to 100")[1]
    assert wrong[0]["kind"] == "wrong_parts_total"
    assert wrong[0]["expected"] == "90"
    assert scan_output("The split is 40%, 35% and 25%") == (1, [])
    shares = scan_output("The shares are 40%, 35% and 30%")[1]
    assert shares[0]["kind"] == "wrong_percent_shares"
    assert shares[0]["claimed"] == "105%"


def test_division_by_zero_and_non_arithmetic_numbers_ignored():
    wrong = scan_output("10 / 0 = 0")[1]
    assert wrong[0]["kind"] == "division_by_zero"
    assert scan_output("Version 1.46.0 released on 2026-12-17") == (0, [])
    assert scan_output("30 days, 12 seats and 45 trials") == (0, [])


def test_agent_tag_filters_and_worst_first():
    audit = arithmetic([
        _trace([_out("2 + 2 = 5 and 3 + 3 = 7")], agent="bad-agent",
               tags=["prod"]),
        _trace([_out("2 + 2 = 4")], agent="good-agent"),
    ])
    assert audit["claims_checked"] == 3
    assert audit["total_errors"] == 2
    assert audit["by_agent"][0]["agent_name"] == "bad-agent"
    assert audit["by_agent"][0]["claim_error_rate"] == 1.0
    assert audit["worst_steps"][0]["error_count"] == 2
    only = arithmetic([
        _trace([_out("2 + 2 = 5")], agent="bad-agent", tags=["prod"]),
        _trace([_out("2 + 2 = 5")], agent="other"),
    ], tag="prod")
    assert only["total_traces"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app())
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "seats?"}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": ANSWER,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{trace['id']}/judge")
    body = client.get("/metrics/arithmetic").json()
    assert body["verdict"] == "errors_found"
    assert body["worst_steps"][0]["judge_passed"] is True
    assert body["worst_steps"][0]["examples"][0]["expected"] == "42"
