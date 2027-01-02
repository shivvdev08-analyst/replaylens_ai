"""Logistic-distribution audit: pi^2 s^2/3."""
from fastapi.testclient import TestClient

from app import __version__
from app.logistic_distribution import (
    extract_logistic_distribution, logistic_distribution)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Logistic(mu=0, s=1): mean = median = mode = 0,
# variance = pi^2/3 = 3.2899, sd = pi/sqrt(3)
# = 1.8138, P(X <= 1) = sigmoid(1) = 0.7311,
# P(X > 0) = 0.5, f(0) = 1/(4s) = 0.25.
EVIDENCE = ("Logistic distribution with location "
            "mu = 0, scale s = 1, so the variance "
            "is 1.")
WRONG = EVIDENCE
RIGHT = ("Logistic distribution with location mu = 0, "
         "scale s = 1, P(X <= 1) = 0.7311, "
         "P(X > 0) = 0.5, f(0) = 0.25, "
         "mean = 0, variance = 3.2899, "
         "standard deviation = 1.8138, "
         "median = 0, mode = 0.")
REQUEST = "What is the logistic variance?"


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
    return [f["kind"]
            for f in extract_logistic_distribution(text)]


def test_grounded_s_squared_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_logistic_distribution(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "pi^2 s^2 / 3" in found[0]["detail"]
    assert "s^2 quoted as the variance" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Sd = s, mean/median/mode = s.
    found = extract_logistic_distribution(
        "Logistic distribution with location mu = 0, "
        "scale s = 1, standard deviation = 1, "
        "mean = 1, median = 1, mode = 1.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "s quoted as the sd" in found[1]["detail"]
    # Median = mu + s ln 3 is the third quartile.
    found = extract_logistic_distribution(
        "Logistic distribution with location mu = 0, "
        "scale s = 1, median = 1.0986.")
    assert [f["kind"] for f in found] == ["wrong_median"]
    assert "third quartile" in found[0]["detail"]
    # Density as point probability, normal CDF.
    found = extract_logistic_distribution(
        "Logistic distribution with location mu = 0, "
        "scale s = 1, P(X = 0) = 0.25, "
        "P(X <= 1) = 0.8413.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "heavier tails" in found[1]["detail"]
    # CDF as density, normal density.
    found = extract_logistic_distribution(
        "Logistic distribution with location mu = 0, "
        "scale s = 1, f(0) = 0.5.")
    assert [f["kind"] for f in found] == ["wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    found = extract_logistic_distribution(
        "Logistic distribution with location mu = 0, "
        "scale s = 1, f(0) = 0.3989.")
    assert [f["kind"] for f in found] == ["wrong_density"]
    assert "normal density quoted" in found[0]["detail"]


def test_variants_and_shifted():
    # Bare mu/s naming, percent probability.
    assert _kinds(
        "Logistic-distributed with mu = 2, s = 3, "
        "median = 2, P(X <= 5) = 73.11%, "
        "variance = 29.6088."
    ) == [None, None, None]
    # Greek mu, location/scale naming.
    assert _kinds(
        "Logistic distribution, location = 2, "
        "scale = 3, mode = 2.") == [None]
    assert _kinds(
        "Logistic distribution with μ = 2, s = 3, "
        "median = 2.") == [None]
    # Shifted: mean/median/mode 2, sd pi*3/sqrt(3)
    # = 5.4414, f(2) = 1/(4s) = 0.0833.
    assert _kinds(
        "Logistic distribution with location mu = 2, "
        "scale s = 3, mean = 2, "
        "standard deviation = 5.4414, f(2) = 0.0833, "
        "P(X <= 2) = 0.5."
    ) == [None] * 4


def test_invalid_and_unrelated():
    assert _kinds(
        "Logistic distribution with location mu = 0, "
        "scale s = 0, median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Logistic distribution with location mu = 0, "
        "scale s = -1, median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Logistic distribution with location mu = 0, "
        "scale s = 1, variance = -3.2899."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Logistic distribution with location mu = 0, "
        "scale s = 1, P(X <= 1) = 1.7311."
    ) == ["invalid_configuration"]
    # Bare pair not parsed (parameter order varies),
    # no name, conditional.
    assert _kinds("Logistic(0, 1): variance = 1.") == []
    assert _kinds(
        "With mu = 0, s = 1, variance = 1.") == []
    assert _kinds(
        "Logistic distribution with mu = 0, "
        "s = 1 given that it rained, "
        "variance = 1.") == []
    # Logistic regression is a classifier, not this
    # distribution -- never parsed.
    assert _kinds(
        "Logistic regression with mu = 0, s = 1, "
        "variance = 1.") == []
    assert _kinds(
        "The logistic regression model has "
        "mean = 0, variance = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = logistic_distribution(traces)
    assert report["verdict"] == "errors_found"
    assert report[
        "logistic_distribution_claims_checked"] == 9
    assert report[
        "logistic_distribution_claims_correct"] == 8
    assert report[
        "logistic_distribution_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert logistic_distribution(traces, tag="stats")[
        "total_traces"] == 1
    empty = logistic_distribution([_trace([_out("Hello.")])])
    assert empty["verdict"] == \
        "no_logistic_distribution_claims"
    assert empty["logistic_distribution_error_rate"] is None
    # A logistic-regression-only trace has no claims.
    regression_only = logistic_distribution([_trace([_out(
        "Logistic regression with mu = 0, s = 1, "
        "variance = 1.")])])
    assert regression_only["verdict"] == \
        "no_logistic_distribution_claims"

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/logistic-distribution").json()
        assert "logistic_distribution_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]
