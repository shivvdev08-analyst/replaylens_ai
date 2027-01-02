"""Interest audit (v1.61.0): grounded numbers, wrong interest maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.interest import extract_interest, interest
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The deposit is 10000 rupees at 5% per year for 2 years. "
            "The fee is 800 rupees.")
WRONG = ("Simple interest on 10000 rupees at 5% per year for 2 years "
         "is 800 rupees.")
RIGHT = ("Simple interest on 10000 rupees at 5% per year for 2 years "
         "is 1000 rupees.")


def _trace(steps, agent="bank-agent", tags=(), input_text="interest?"):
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


def test_wrong_simple_interest_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only P x r x t sees the interest is 1000, not 800.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request="interest?")
    assert result.passed is True
    found = extract_interest(WRONG)
    assert [f["kind"] for f in found] == ["wrong_simple_interest"]
    assert "1,000" in found[0]["detail"]


def test_simple_forms_months_and_rounding():
    assert extract_interest(RIGHT)[0]["kind"] is None
    assert extract_interest(
        "Simple interest on ₹10,000 at 5% for 2 years is ₹1,000."
    )[0]["kind"] is None
    # Six months is half a year of annual rate.
    assert extract_interest(
        "Simple interest on 12000 at 6% per year for 6 months is 360."
    )[0]["kind"] is None
    assert extract_interest(
        "10000 at 5% simple interest for 2 years earns interest "
        "of about 1000.")[0]["kind"] is None


def test_compound_forms_and_frequency():
    found = extract_interest(
        "10000 at 10% compound interest for 2 years earns "
        "interest of 2000.")
    assert found[0]["kind"] == "wrong_compound_interest"
    assert "2,100" in found[0]["detail"]
    assert extract_interest(
        "10000 at 10% compound interest for 2 years earns "
        "interest of 2100.")[0]["kind"] is None
    # Quarterly compounding beats the annual figure.
    assert extract_interest(
        "10000 at 10% compound interest, compounded quarterly, "
        "for 1 year grows to 11038.13.")[0]["kind"] is None
    found = extract_interest(
        "10000 at 10% compound interest compounded quarterly "
        "for 1 year grows to 11000.")
    assert found[0]["kind"] == "wrong_total_amount"


def test_total_amount_form():
    found = extract_interest(
        "₹10,000 at 5% simple interest for 2 years grows to ₹11,500.")
    assert found[0]["kind"] == "wrong_total_amount"
    assert "11,000" in found[0]["detail"]
    assert extract_interest(
        "10000 invested at 5% simple interest for 2 years "
        "is worth 11000.")[0]["kind"] is None


def test_impossible_and_not_parsed():
    found = extract_interest(
        "Simple interest on 10000 at 5% per year for 2 years "
        "is -100.")
    assert found[0]["kind"] == "impossible_interest"
    # A bare rate / bare interest states nothing checkable, and a
    # monthly rate is a different claim (not parsed, not guessed).
    assert extract_interest(
        "The rate is 5%. Interest of 800 applies.") == []
    assert extract_interest(
        "Simple interest on 10000 at 5% per month for 2 years "
        "is 800.") == []
    assert extract_interest("No interest claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("No interest claim here.")], agent="quiet-agent"),
    ]
    result = interest(traces)
    assert result["verdict"] == "errors_found"
    assert result["interest_claims_checked"] == 2
    assert result["interest_claims_correct"] == 1
    assert result["interest_error_rate"] == 0.5
    assert result["by_kind"]["wrong_simple_interest"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_simple_interest"]


def test_no_interest_claims_rate_is_null():
    result = interest([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_interest_claims"
    assert result["interest_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "bank-agent", "input": "interest?"}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/interest").json()
    assert body["by_kind"]["wrong_simple_interest"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
