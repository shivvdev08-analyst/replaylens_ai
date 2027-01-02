"""Logarithms audit: grounded numbers, wrong logs."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.logarithms import extract_logarithms, logarithms
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The values 2, 8 and 4 appear in the log table.")
WRONG = "Log base 2 of 8 is 4."
RIGHT = "Log base 2 of 8 is 3."
REQUEST = "What is log base 2 of 8?"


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


def test_wrong_logarithm_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only log maths sees log2(8) = 3, not 4 (that would be 2^4).
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_logarithms(WRONG)
    assert [f["kind"] for f in found] == ["wrong_logarithm"]
    assert "is 3, not 4" in found[0]["detail"]


def test_logarithm_forms_correct_and_wrong():
    assert extract_logarithms(RIGHT)[0]["kind"] is None
    assert extract_logarithms("log2(8) = 3.")[0]["kind"] is None
    assert extract_logarithms("log_2(8) = 4.")[0]["kind"] == \
        "wrong_logarithm"
    assert extract_logarithms("log10(1000) is 3.")[0]["kind"] is None
    assert extract_logarithms("log10(1000) is 2.")[0]["kind"] == \
        "wrong_logarithm"
    assert extract_logarithms(
        "The logarithm of 100 to base 10 is 2.")[0]["kind"] is None
    assert extract_logarithms("ln(e) is 1.")[0]["kind"] is None
    assert extract_logarithms("ln(e) is 2.")[0]["kind"] == \
        "wrong_logarithm"
    # The classic traps: log of 1 is 0, log of the base is 1,
    # and a fraction below 1 gives a negative log.
    assert extract_logarithms("ln(1) = 0.")[0]["kind"] is None
    assert extract_logarithms(
        "Log base 2 of 1 is 1.")[0]["kind"] == "wrong_logarithm"
    assert extract_logarithms(
        "Log base 5 of 5 is 1.")[0]["kind"] is None
    assert extract_logarithms(
        "Log base 2 of 1/2 is -1.")[0]["kind"] is None
    assert extract_logarithms(
        "Log base 2 of 0.5 is 1.")[0]["kind"] == "wrong_logarithm"


def test_rounding_and_about_tolerance():
    assert extract_logarithms(
        "log10(2) is 0.301.")[0]["kind"] is None
    assert extract_logarithms(
        "log10(2) is about 0.3.")[0]["kind"] is None
    assert extract_logarithms(
        "log10(2) is 0.5.")[0]["kind"] == "wrong_logarithm"


def test_impossible_and_not_parsed():
    assert extract_logarithms(
        "Log base 2 of -8 is 3.")[0]["kind"] == \
        "impossible_logarithm"
    assert extract_logarithms(
        "Log base 2 of 0 is 0.")[0]["kind"] == \
        "impossible_logarithm"
    assert extract_logarithms(
        "Log base 1 of 10 is 1.")[0]["kind"] == \
        "impossible_logarithm"
    # Bare log(x) is ambiguous (base 10 vs natural): not parsed.
    assert extract_logarithms("log(100) is 3.") == []
    # A bare result states no base/argument: not counted.
    assert extract_logarithms("The answer is 3.") == []
    assert extract_logarithms("No logarithm claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = logarithms(traces)
    assert result["verdict"] == "errors_found"
    assert result["logarithm_claims_checked"] == 2
    assert result["logarithm_claims_correct"] == 1
    assert result["logarithm_error_rate"] == 0.5
    assert result["by_kind"]["wrong_logarithm"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_logarithm"]


def test_no_logarithm_claims_rate_is_null():
    result = logarithms([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_logarithm_claims"
    assert result["logarithm_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "maths-agent", "input": REQUEST}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/logarithms").json()
    assert body["by_kind"]["wrong_logarithm"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
