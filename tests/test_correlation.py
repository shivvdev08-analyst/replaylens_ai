"""Correlation audit: grounded numbers, wrong r."""
from fastapi.testclient import TestClient

from app import __version__
from app.correlation import correlation, extract_correlation
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The correlation between x values 1, 2, 3, 4 and "
            "y values 2, 4, 6, 8 is listed with value 0.9 "
            "in the table.")
WRONG = ("The correlation between x values 1, 2, 3, 4 and "
         "y values 2, 4, 6, 8 is 0.9.")
RIGHT = ("The correlation between x values 1, 2, 3, 4 and "
         "y values 2, 4, 6, 8 is 1.")
REQUEST = ("What is the correlation between x values 1, 2, 3, 4 "
           "and y values 2, 4, 6, 8?")
X = "x values 1, 2, 3, 4"
Y = "y values 2, 4, 6, 8"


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
    found = extract_correlation(text)
    assert len(found) == 1, (text, found)
    return found[0]["kind"]


def test_wrong_correlation_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only relationship maths sees y = 2x exactly, so r = 1.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_correlation(WRONG)
    assert [f["kind"] for f in found] == ["wrong_correlation"]
    assert "is 1, not 0.9" in found[0]["detail"]


def test_correlation_values_and_sign():
    assert _kind(RIGHT) is None
    # Perfect negative relationship.
    assert _kind(
        "The correlation between x values 1, 2, 3, 4 and "
        "y values 8, 6, 4, 2 is -1.") is None
    assert _kind(
        "The correlation between x values 1, 2, 3, 4 and "
        "y values 8, 6, 4, 2 is 1.") == "wrong_correlation"
    # r = 0.866025... for x 1,2,3 / y 1,2,2; rounding honoured.
    assert _kind(
        "The correlation between x values 1, 2, 3 and "
        "y values 1, 2, 2 is 0.87.") is None
    assert _kind(
        "The correlation between x values 1, 2, 3 and "
        "y values 1, 2, 2 is 0.86.") == "wrong_correlation"
    # Bracket and pairs forms.
    assert _kind(
        "The correlation between x = [1, 2, 3] and "
        "y = [2, 4, 6] is 1.") is None
    assert _kind(
        "The correlation of pairs (1, 2), (2, 4), (3, 6) "
        "is 1.") is None


def test_covariance_conventions():
    assert _kind(
        f"The population covariance between {X} and {Y} "
        "is 2.5.") is None
    # Sample divides by n - 1: 10 / 3 = 3.333333.
    assert _kind(
        f"The sample covariance between {X} and {Y} "
        "is 3.33.") is None
    assert _kind(
        f"The sample covariance between {X} and {Y} "
        "is 2.5.") == "wrong_covariance"
    # Unqualified: either convention accepted, neither flagged.
    assert _kind(f"The covariance between {X} and {Y} is 2.5.") is None
    assert _kind(f"The covariance between {X} and {Y} is 3.33.") is None
    found = extract_correlation(
        f"The covariance between {X} and {Y} is 4.")
    assert found[0]["kind"] == "wrong_covariance"
    assert "(population)" in found[0]["detail"]
    assert "(sample)" in found[0]["detail"]


def test_constant_series():
    # Constant x: covariance 0, but correlation undefined.
    assert _kind(
        "The covariance between x values 3, 3, 3 and "
        "y values 1, 2, 3 is 0.") is None
    found = extract_correlation(
        "The correlation between x values 3, 3, 3 and "
        "y values 1, 2, 3 is 0.")
    assert found[0]["kind"] == "wrong_correlation"
    assert "undefined" in found[0]["detail"]
    # Sample covariance of one pair is undefined.
    found = extract_correlation(
        "The sample covariance between x values 1 and "
        "y values 2 is 0.")
    assert found[0]["kind"] == "wrong_covariance"
    assert "undefined" in found[0]["detail"]


def test_correlation_from_covariance_and_sds():
    assert _kind(
        "The correlation with covariance 2.5 and standard "
        "deviations 1.25 and 2 is 1.") is None
    assert _kind(
        "The correlation with covariance 2.5 and standard "
        "deviations 1.25 and 2 is 0.5.") == "wrong_correlation"
    # Covariance larger than sd_x * sd_y implies |r| > 1.
    assert _kind(
        "The correlation with covariance 3 and standard "
        "deviations 1.25 and 2 is 1.") == "impossible_correlation"


def test_r_squared():
    assert _kind("r is 0.8, so r-squared is 0.64.") is None
    # Sign disappears when squaring.
    assert _kind(
        "r is -0.8, so the coefficient of determination "
        "is 0.64.") is None
    found = extract_correlation("r is 0.8, so r-squared is 0.8.")
    assert found[0]["kind"] == "wrong_r_squared"
    assert "is 0.64, not 0.8" in found[0]["detail"]


def test_impossible_correlation():
    assert _kind(
        "The correlation coefficient is 1.2.") == \
        "impossible_correlation"
    assert _kind(
        "The correlation coefficient is -1.5.") == \
        "impossible_correlation"


def test_rounding_approximate_and_not_parsed():
    assert _kind(
        "The correlation between x values 1, 2, 3 and "
        "y values 1, 2, 2 is about 0.9.") is None
    # Bare in-range result states no series: not counted.
    assert extract_correlation("The correlation is 0.5.") == []
    # Unequal lengths: pairing unknowable, not counted.
    assert extract_correlation(
        "The correlation between x values 1, 2, 3 and "
        "y values 1, 2 is 1.") == []
    assert extract_correlation("No relationship claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = correlation(traces)
    assert result["verdict"] == "errors_found"
    assert result["correlation_claims_checked"] == 2
    assert result["correlation_claims_correct"] == 1
    assert result["correlation_error_rate"] == 0.5
    assert result["by_kind"]["wrong_correlation"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_correlation"]


def test_no_correlation_claims_rate_is_null():
    result = correlation([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_correlation_claims"
    assert result["correlation_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "stats-agent", "input": REQUEST}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/correlation").json()
    assert body["by_kind"]["wrong_correlation"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
