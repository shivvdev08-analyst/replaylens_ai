"""Birnbaum-Saunders audit: beta is the median."""
from fastapi.testclient import TestClient

from app import __version__
from app.birnbaum_saunders import (
    birnbaum_saunders, extract_birnbaum_saunders)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Birnbaum-Saunders alpha = 0.5, beta = 2:
# mean 2.25 (not beta), variance 1.3125 (not
# (alpha*beta)^2 = 1), sd 1.1456 (not
# alpha*beta), median 2, mode 1.5370,
# skewness 1.4548 (not alpha), P(X <= 2) = 0.5,
# P(X <= 4) = 0.9214, P(X > 4) = 0.0786,
# density at beta 0.3989.
EVIDENCE = ("Birnbaum-Saunders distribution with "
            "alpha = 0.5 and beta = 2, "
            "so the mean is 2.")
WRONG = EVIDENCE
RIGHT = ("Birnbaum-Saunders distribution with "
         "alpha = 0.5 and beta = 2, "
         "P(X <= 2) = 0.5, "
         "P(X <= 4) = 0.9214, P(X > 4) = 0.0786, "
         "mean = 2.25, variance = 1.3125, "
         "standard deviation = 1.1456, "
         "median = 2, mode = 1.5370, "
         "skewness = 1.4548.")
REQUEST = "What is the Birnbaum-Saunders mean?"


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
            for f in extract_birnbaum_saunders(text)]


def test_grounded_beta_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_birnbaum_saunders(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "beta quoted as the mean" in found[0]["detail"]


def test_correct_all_nine_and_traps():
    assert _kinds(RIGHT) == [None] * 9
    # Greek parameters and the fatigue-life alias.
    assert _kinds(
        "Fatigue-life variable with α = 0.5 "
        "and β = 2, mean = 2.25, median = 2, "
        "P(X <= 2) = 0.5."
    ) == [None] * 3
    # Normal CDF, density as point probability,
    # wrong tail.
    found = extract_birnbaum_saunders(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2, "
        "P(X <= 4) = 0.9772, P(X = 2) = 0.3989, "
        "P(X > 4) = 0.9214.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "normal CDF with mean beta" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    # (alpha*beta)^2 as variance, alpha*beta as
    # sd, beta as mode, alpha as skewness.
    found = extract_birnbaum_saunders(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2, variance = 1.")
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "(alpha*beta)^2 quoted" in found[0]["detail"]
    found = extract_birnbaum_saunders(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2, "
        "standard deviation = 1.")
    assert [f["kind"] for f in found] == [
        "wrong_standard_deviation"]
    assert "alpha*beta quoted as the sd" in found[0]["detail"]
    found = extract_birnbaum_saunders(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2, mode = 2.")
    assert [f["kind"] for f in found] == ["wrong_mode"]
    assert "beta quoted as the mode" in found[0]["detail"]
    found = extract_birnbaum_saunders(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2, skewness = 0.5.")
    assert [f["kind"] for f in found] == ["wrong_skewness"]
    assert "alpha quoted as the skewness" in found[0]["detail"]


def test_invalid_and_not_parsed():
    assert _kinds(
        "Birnbaum-Saunders distribution with "
        "alpha = 0 and beta = 2, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = -2, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2, "
        "P(X <= 4) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2, "
        "variance = -1."
    ) == ["invalid_configuration"]
    # Bare BirnbaumSaunders(...), plain normal,
    # missing beta and conditional not parsed.
    assert _kinds(
        "BirnbaumSaunders(0.5, 2): mean = 2.") == []
    assert _kinds(
        "Normal distribution with alpha = 0.5 "
        "and beta = 2, mean = 2.") == []
    assert _kinds(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5, mean = 2.") == []
    assert _kinds(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2 given "
        "that it rained, mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = birnbaum_saunders(traces)
    assert report["verdict"] == "errors_found"
    assert report["birnbaum_saunders_claims_checked"] == 10
    assert report["birnbaum_saunders_claims_correct"] == 9
    assert report["birnbaum_saunders_error_rate"] == 0.1
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert birnbaum_saunders(traces, tag="stats")[
        "total_traces"] == 1
    empty = birnbaum_saunders([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_birnbaum_saunders_claims"
    assert empty["birnbaum_saunders_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/birnbaum-saunders").json()
        assert "birnbaum_saunders_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2, "
        "P(X <= 4) = 92.14%.") == [None]
    assert _kinds(
        "Birnbaum-Saunders distribution with "
        "alpha = 0.5 and beta = 2, "
        "mean is about 2.3.") == [None]
