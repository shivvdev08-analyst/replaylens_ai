"""Variance audit: grounded numbers, wrong spread."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.variance import extract_variance, variance

EVIDENCE = ("The population variance of 2, 4, 4, 4, 5, 5, 7 and 9 "
            "is listed with value 5 in the table.")
WRONG = "The population variance of 2, 4, 4, 4, 5, 5, 7 and 9 is 5."
RIGHT = "The population variance of 2, 4, 4, 4, 5, 5, 7 and 9 is 4."
REQUEST = ("What is the population variance of "
           "2, 4, 4, 4, 5, 5, 7 and 9?")
LIST = "2, 4, 4, 4, 5, 5, 7 and 9"


def _trace(steps, agent="stats-agent", tags=(),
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
    found = extract_variance(text)
    assert len(found) == 1, (text, found)
    return found[0]["kind"]


def test_wrong_variance_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only spread maths sees mean 5, squared deviations sum 32,
    # population variance 32 / 8 = 4, not 5.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_variance(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "is 4, not 5" in found[0]["detail"]


def test_population_and_sample_conventions():
    assert _kind(RIGHT) is None
    # Sample divides by n - 1: 32 / 7 = 4.571429.
    assert _kind(f"The sample variance of {LIST} is 4.57.") is None
    assert _kind(f"The sample variance of {LIST} is 4.") == \
        "wrong_variance"
    assert _kind(
        f"The population standard deviation of {LIST} is 2.") is None
    assert _kind(
        f"The sample standard deviation of {LIST} is 2.14.") is None
    assert _kind(
        f"The population standard deviation of {LIST} is 4.") == \
        "wrong_standard_deviation"
    # Unqualified: either convention is accepted, neither is flagged.
    assert _kind(f"The variance of {LIST} is 4.") is None
    assert _kind(f"The variance of {LIST} is 4.57.") is None
    found = extract_variance(f"The variance of {LIST} is 6.")
    assert found[0]["kind"] == "wrong_variance"
    assert "(population)" in found[0]["detail"]
    assert "(sample)" in found[0]["detail"]


def test_single_value_and_constant_list():
    # One value: population variance 0, sample undefined (n - 1 = 0).
    assert _kind("The population variance of 5 is 0.") is None
    found = extract_variance("The sample variance of 5 is 0.")
    assert found[0]["kind"] == "wrong_variance"
    assert "undefined" in found[0]["detail"]
    # No spread at all: variance and standard deviation are 0.
    assert _kind("The variance of 3, 3 and 3 is 0.") is None
    assert _kind(
        "The standard deviation of 3, 3 and 3 is 1.") == \
        "wrong_standard_deviation"


def test_variance_standard_deviation_relation():
    assert _kind(
        "The variance is 25, so the standard deviation is 5.") is None
    assert _kind(
        "The variance is 25, so the standard deviation is 4.") == \
        "wrong_standard_deviation"
    assert _kind(
        "The standard deviation is 5, so the variance is 25.") is None
    assert _kind(
        "The standard deviation is 5, so the variance is 20.") == \
        "wrong_variance"


def test_z_score():
    assert _kind(
        "The z-score of 70 with mean 50 and standard "
        "deviation 10 is 2.") is None
    found = extract_variance(
        "The z-score of 70 with mean 50 and standard "
        "deviation 10 is 3.")
    assert found[0]["kind"] == "wrong_z_score"
    assert "is 2, not 3" in found[0]["detail"]
    # Below the mean: negative z-score.
    assert _kind(
        "The z-score of 30 with mean 50 and standard "
        "deviation 10 is -2.") is None
    # Zero spread: z-score is undefined.
    assert _kind(
        "The z-score of 70 with mean 50 and standard "
        "deviation 0 is 2.") == "wrong_z_score"


def test_impossible_negative_spread():
    assert _kind("The variance is -4.") == "impossible_spread"
    assert _kind(
        "The standard deviation is -2.") == "impossible_spread"
    assert _kind(
        f"The population variance of {LIST} is -4.") == \
        "impossible_spread"


def test_rounding_and_approximate():
    assert _kind(f"The sample variance of {LIST} is about 4.6.") is None
    assert _kind(f"The sample variance of {LIST} is 4.58.") == \
        "wrong_variance"


def test_not_parsed_forms():
    # A bare result states no list: not counted.
    assert extract_variance("The variance is 4.") == []
    assert extract_variance("No spread claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = variance(traces)
    assert result["verdict"] == "errors_found"
    assert result["variance_claims_checked"] == 2
    assert result["variance_claims_correct"] == 1
    assert result["variance_error_rate"] == 0.5
    assert result["by_kind"]["wrong_variance"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_variance"]


def test_no_variance_claims_rate_is_null():
    result = variance([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_variance_claims"
    assert result["variance_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "stats-agent", "input": REQUEST}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/variance").json()
    assert body["by_kind"]["wrong_variance"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
