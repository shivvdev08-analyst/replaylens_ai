"""Trigonometry audit: grounded numbers, wrong trig."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.trigonometry import extract_trigonometry, trigonometry

EVIDENCE = ("The trig table lists sin 30 degrees and the "
            "value 0.6.")
WRONG = "sin 30 degrees is 0.6."
RIGHT = "sin 30 degrees is 0.5."
REQUEST = "What is sin 30 degrees?"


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


def _kind(text):
    found = extract_trigonometry(text)
    assert len(found) == 1, (text, found)
    return found[0]["kind"]


def test_wrong_sine_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only trig maths sees sin 30 degrees = 0.5, not 0.6.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_trigonometry(WRONG)
    assert [f["kind"] for f in found] == ["wrong_trig_value"]
    assert "is 0.5, not 0.6" in found[0]["detail"]


def test_degree_forms_and_classic_traps():
    assert _kind(RIGHT) is None
    assert _kind("cos(60°) = 0.5.") is None
    assert _kind("sine of 30 degrees is 0.5.") is None
    # Classic traps: sin 0 = 0, cos 0 = 1, sin 90 = 1, cos 90 = 0.
    assert _kind("sin 0 degrees is 0.") is None
    assert _kind("cos 0 degrees is 0.") == "wrong_trig_value"
    assert _kind("sin 90 degrees is 1.") is None
    assert _kind("cos 90 degrees is 0.") is None
    assert _kind("tan 45 degrees is 1.") is None
    assert _kind("tan 45 degrees is 2.") == "wrong_trig_value"
    # Periodic: sin 390 degrees = sin 30 degrees.
    assert _kind("sin 390 degrees is 0.5.") is None


def test_radian_and_pi_forms():
    assert _kind("sin(pi/6) is 0.5.") is None
    assert _kind("sin(pi/6) is 1/2.") is None
    assert _kind("cos(pi/3) is 0.6.") == "wrong_trig_value"
    assert _kind("tan(pi/4) is 1.") is None
    assert _kind("sin 1.57 radians is about 1.") is None


def test_reciprocal_functions():
    assert _kind("sec 60 degrees is 2.") is None
    assert _kind("csc 30 degrees is 2.") is None
    assert _kind("cot 45 degrees is 1.") is None
    assert _kind("sec 60 degrees is 0.5.") == "wrong_trig_value"


def test_undefined_values():
    assert _kind("tan 90 degrees is undefined.") is None
    found = extract_trigonometry("tan 90 degrees is 0.")
    assert found[0]["kind"] == "undefined_trig_value"
    assert "is undefined, not 0" in found[0]["detail"]
    assert _kind("csc 0 degrees is 1.") == "undefined_trig_value"
    assert _kind("cot 180 degrees is 0.") == "undefined_trig_value"
    # Claiming undefined where the value exists is also wrong.
    assert _kind("sin 90 degrees is undefined.") == \
        "wrong_trig_value"


def test_rounding_fractions_and_sqrt_forms():
    # Rounding to the stated places is honoured.
    assert _kind("sin 45 degrees is 0.71.") is None
    assert _kind("sin 45 degrees is 0.72.") == "wrong_trig_value"
    assert _kind("sin 45 degrees is sqrt(2)/2.") is None
    assert _kind("cos 30 degrees is sqrt(3)/2.") is None
    assert _kind("sin 30 degrees is about 0.5.") is None


def test_not_parsed_forms():
    # Bare angle: degrees vs radians is ambiguous, skipped.
    assert extract_trigonometry("sin(30) is 0.5.") == []
    # A bare result states no function/angle: not counted.
    assert extract_trigonometry("The answer is 0.5.") == []
    assert extract_trigonometry("No trig claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = trigonometry(traces)
    assert result["verdict"] == "errors_found"
    assert result["trigonometry_claims_checked"] == 2
    assert result["trigonometry_claims_correct"] == 1
    assert result["trigonometry_error_rate"] == 0.5
    assert result["by_kind"]["wrong_trig_value"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_trig_value"]


def test_no_trigonometry_claims_rate_is_null():
    result = trigonometry([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_trigonometry_claims"
    assert result["trigonometry_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "maths-agent", "input": REQUEST}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/trigonometry").json()
    assert body["by_kind"]["wrong_trig_value"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
