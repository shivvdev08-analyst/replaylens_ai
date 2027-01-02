"""Powers & roots audit: grounded numbers, wrong powers."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.powers import extract_powers, powers

EVIDENCE = ("The values 2, 10 and 512 appear in the power table.")
WRONG = "2 to the power of 10 is 512."
RIGHT = "2 to the power of 10 is 1024."
REQUEST = "What is 2 to the power of 10?"


def _trace(steps, agent="maths-agent", tags=(),
           input_text=REQUEST):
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


def test_wrong_power_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only exponent maths sees 2^10 = 1024, not 512 (that is 2^9).
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_powers(WRONG)
    assert [f["kind"] for f in found] == ["wrong_power"]
    assert "1,024" in found[0]["detail"]


def test_power_forms_correct_and_wrong():
    assert extract_powers(RIGHT)[0]["kind"] is None
    assert extract_powers("2^10 = 1024.")[0]["kind"] is None
    assert extract_powers("2 ** 10 = 512.")[0]["kind"] == "wrong_power"
    assert extract_powers("12 squared is 144.")[0]["kind"] is None
    assert extract_powers("12 squared is 124.")[0]["kind"] == \
        "wrong_power"
    assert extract_powers("The cube of 5 is 125.")[0]["kind"] is None
    assert extract_powers("5 cubed is 100.")[0]["kind"] == "wrong_power"
    # Zero and negative exponents are the classic traps.
    assert extract_powers("5^0 is 1.")[0]["kind"] is None
    assert extract_powers("5^0 is 0.")[0]["kind"] == "wrong_power"
    assert extract_powers("2^-2 is 0.25.")[0]["kind"] is None
    assert extract_powers("2^-2 is -4.")[0]["kind"] == "wrong_power"


def test_roots_correct_wrong_and_rounding():
    assert extract_powers(
        "The square root of 144 is 12.")[0]["kind"] is None
    found = extract_powers("The square root of 144 is 13.")
    assert found[0]["kind"] == "wrong_root"
    assert "is 12" in found[0]["detail"]
    assert extract_powers("Cube root of 27 is 3.")[0]["kind"] is None
    assert extract_powers("The cube root of -27 is -3.")[0]["kind"] \
        is None
    assert extract_powers("4th root of 81 is 3.")[0]["kind"] is None
    assert extract_powers("√144 = 12.")[0]["kind"] is None
    # Rounding to the decimals shown, and about-tolerance.
    assert extract_powers(
        "The square root of 2 is 1.41.")[0]["kind"] is None
    assert extract_powers(
        "The square root of 2 is about 1.4.")[0]["kind"] is None
    assert extract_powers(
        "The square root of 2 is 1.5.")[0]["kind"] == "wrong_root"


def test_impossible_and_not_parsed():
    assert extract_powers("0^-1 is 0.")[0]["kind"] == \
        "impossible_power"
    assert extract_powers("0^0 is 1.")[0]["kind"] == "impossible_power"
    assert extract_powers(
        "The square root of -9 is 3.")[0]["kind"] == \
        "impossible_power"
    # Scientific notation belongs to the product, not 10^4 alone.
    assert extract_powers("3 x 10^4 = 30,000.") == []
    # A bare result states no base/exponent: not counted.
    assert extract_powers("The answer is 1024.") == []
    assert extract_powers("No power claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = powers(traces)
    assert result["verdict"] == "errors_found"
    assert result["power_claims_checked"] == 2
    assert result["power_claims_correct"] == 1
    assert result["power_error_rate"] == 0.5
    assert result["by_kind"]["wrong_power"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_power"]


def test_no_power_claims_rate_is_null():
    result = powers([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_power_claims"
    assert result["power_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "maths-agent", "input": REQUEST}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/powers").json()
    assert body["by_kind"]["wrong_power"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
