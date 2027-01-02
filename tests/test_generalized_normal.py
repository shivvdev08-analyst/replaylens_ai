"""Generalized normal audit: alpha is not sd."""
from fastapi.testclient import TestClient

from app import __version__
from app.generalized_normal import (
    generalized_normal, extract_generalized_normal)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Generalized normal mu = 1, alpha = 2, beta = 4:
# mean = median = mode = 1, variance 1.3520 (not
# alpha^2 = 4, not plain-normal alpha^2/2 = 2, not
# Laplace 2*alpha^2 = 8), sd 1.1627 (not alpha),
# P(X <= 1) = 0.5, P(X <= 3) = 0.9660 (not the
# plain-normal sigma = alpha 0.8413), P(X > 3) =
# 0.0340, density at mu 0.2758.
EVIDENCE = ("Generalized normal distribution with mu = 1, "
            "alpha = 2 and beta = 4, "
            "so the variance is 4.")
WRONG = EVIDENCE
RIGHT = ("Generalized normal distribution with mu = 1, "
         "alpha = 2 and beta = 4, "
         "P(X <= 1) = 0.5, "
         "P(X <= 3) = 0.9660, P(X > 3) = 0.0340, "
         "mean = 1, variance = 1.3520, "
         "standard deviation = 1.1627, "
         "median = 1, mode = 1.")
REQUEST = "What is the generalized normal variance?"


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
            for f in extract_generalized_normal(text)]


def test_grounded_alpha_squared_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_generalized_normal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "alpha^2 quoted as the variance" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # "Exponential power", beta = 1 reduces to
    # Laplace: variance 2*alpha^2 = 8.
    assert _kinds(
        "Exponential power variable with mu = 1, "
        "alpha = 2 and beta = 1, "
        "variance = 8, P(X <= 3) = 0.8161."
    ) == [None, None]
    # beta = 2 reduces to plain normal with
    # sigma = alpha/sqrt(2): variance alpha^2/2.
    assert _kinds(
        "Generalized normal distributed with mu = 1, "
        "alpha = 2 and beta = 2, "
        "mean = 1, median = 1, mode = 1, "
        "variance = 2, standard deviation = 1.4142, "
        "P(X <= 3) = 0.9214."
    ) == [None] * 6
    # Plain-normal CDF, density as point
    # probability, wrong tail.
    found = extract_generalized_normal(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, "
        "P(X <= 3) = 0.8413, P(X = 1) = 0.2758, "
        "P(X > 3) = 0.9660.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "plain-normal CDF" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    # Alpha as sd, plain-normal and Laplace
    # variances.
    found = extract_generalized_normal(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, "
        "standard deviation = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_standard_deviation"]
    assert "alpha quoted as the sd" in found[0]["detail"]
    found = extract_generalized_normal(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, variance = 2.")
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "alpha^2/2 quoted" in found[0]["detail"]
    found = extract_generalized_normal(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, variance = 8.")
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "2*alpha^2 quoted" in found[0]["detail"]


def test_invalid_and_not_parsed():
    assert _kinds(
        "Generalized normal distribution with mu = 1, "
        "alpha = 0 and beta = 4, variance = 4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = -4, variance = 4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, "
        "P(X <= 3) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, "
        "variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, "
        "standard deviation = -1."
    ) == ["invalid_configuration"]
    # Bare GeneralizedNormal(...), plain normal,
    # Laplace, missing beta and conditional
    # sentences not parsed.
    assert _kinds(
        "GeneralizedNormal(1, 2, 4): variance = 4.") == []
    assert _kinds(
        "Normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, variance = 4.") == []
    assert _kinds(
        "Laplace distribution with mu = 1, "
        "alpha = 2 and beta = 4, variance = 4.") == []
    assert _kinds(
        "Generalized normal distribution with mu = 1 "
        "and alpha = 2, variance = 4.") == []
    assert _kinds(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4 given "
        "that it rained, variance = 4.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = generalized_normal(traces)
    assert report["verdict"] == "errors_found"
    assert report["generalized_normal_claims_checked"] == 9
    assert report["generalized_normal_claims_correct"] == 8
    assert report["generalized_normal_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert generalized_normal(traces, tag="stats")[
        "total_traces"] == 1
    empty = generalized_normal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_generalized_normal_claims"
    assert empty["generalized_normal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/generalized-normal").json()
        assert "generalized_normal_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, "
        "P(X <= 3) = 96.60%.") == [None]
    assert _kinds(
        "Generalized normal distribution with mu = 1, "
        "alpha = 2 and beta = 4, "
        "variance is about 1.35.") == [None]
