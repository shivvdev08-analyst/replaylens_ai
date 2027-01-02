"""Uniform audit: range is not the mean."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.uniform import extract_uniform, uniform

# Uniform on [2, 8]: mean = median = 5, variance =
# 36/12 = 3, sd = 6/sqrt(12) = 1.732, density = 1/6 =
# 0.1667, P(X <= 6) = 4/6 = 0.667. Claimed mean 6 is
# the range b - a.
EVIDENCE = ("Uniform distribution on [2, 8], "
            "so the mean is 6.")
WRONG = EVIDENCE
RIGHT = ("Uniform on [2, 8]: P(X <= 6) = 0.667, "
         "mean = 5, variance = 3, "
         "standard deviation = 1.732, median = 5.")
REQUEST = "What is the uniform mean?"


def _trace(steps, agent="stats-agent", tags=()):
    trace = Trace(agent_name=agent, input=REQUEST,
                  tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type,
                    content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed,
                groundedness_score=0.9)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def _kinds(text):
    return [f["kind"] for f in extract_uniform(text)]


def test_grounded_range_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_uniform(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "(a + b) / 2" in found[0]["detail"]
    assert "range" in found[0]["detail"]


def test_correct_all_five_claims():
    assert _kinds(RIGHT) == [None] * 5
    # variance without /12, sd = variance, median =
    # range: named traps.
    found = extract_uniform(
        "Uniform on [2, 8], variance = 36, "
        "standard deviation = 3, median = 6.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median"]
    assert "/12 dropped" in found[0]["detail"]
    assert "square root" in found[1]["detail"]
    assert "range" in found[2]["detail"]
    # Wrong tail: upper tail quoted for the CDF.
    found = extract_uniform(
        "Uniform on [2, 8], P(X <= 6) = 0.333.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"]
    assert "wrong tail" in found[0]["detail"]
    # (b - a) / 2 as mean.
    found = extract_uniform(
        "Uniform on [2, 8], mean = 3.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "only when a = 0" in found[0]["detail"]


def test_words_percent_density_and_point_variants():
    assert _kinds(
        "Uniform between 2 and 8, the probability "
        "X is above 6 is about 33.3%.") == [None]
    # Density inside = 1/6; range quoted instead.
    assert _kinds(
        "Uniform from 2 to 8, the density at "
        "x = 5 is 0.1667.") == [None]
    found = extract_uniform(
        "Uniform on [2, 8], f(5) = 6.")
    assert [f["kind"] for f in found] == ["wrong_density"]
    assert "reciprocal" in found[0]["detail"]
    # Density outside the interval is 0.
    assert _kinds(
        "Uniform on [2, 8], the density at "
        "x = 10 is 0.") == [None]
    # Bare density claim.
    assert _kinds(
        "Uniform a = 2, b = 8, density = 0.1667."
    ) == [None]
    # A single point: P = 0, density is not probability.
    found = extract_uniform(
        "Uniform on [2, 8], P(X = 5) = 0.1667.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"]
    assert "density" in found[0]["detail"]
    # CDF clamps outside the interval.
    assert _kinds(
        "Uniform on [2, 8], P(X <= 10) = 1.") == [None]
    assert _kinds(
        "Uniform on [2, 8], P(X > 10) = 0.") == [None]


def test_invalid_configurations():
    assert _kinds(
        "Uniform on [8, 2], mean = 5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Uniform on [2, 8], P(X <= 6) = 1.4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Uniform on [2, 8], variance = -3."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No "uniform" in the sentence: not parsed.
    assert _kinds("On [2, 8], mean = 6.") == []
    # Discrete uniform is out of scope.
    assert _kinds(
        "Discrete uniform on [2, 8], mean = 6.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = uniform(traces)
    assert report["verdict"] == "errors_found"
    assert report["uniform_claims_checked"] == 6
    assert report["uniform_claims_correct"] == 5
    assert report["uniform_error_rate"] == 0.167
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert uniform(traces, tag="stats")[
        "total_traces"] == 1
    empty = uniform([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_uniform_claims"
    assert empty["uniform_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/uniform").json()
        assert "uniform_claims_checked" in body
        assert "wrong_median" in body["by_kind"]
