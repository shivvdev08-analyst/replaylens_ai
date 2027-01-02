"""Asymmetric Laplace audit: mu is the mode."""
from fastapi.testclient import TestClient

from app import __version__
from app.asymmetric_laplace import (
    asymmetric_laplace, extract_asymmetric_laplace)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Asymmetric Laplace mu = 1, sigma = 2, kappa = 2:
# mean -1.1213 (not mu), variance 8.5 (not
# sigma^2 = 4), sd 2.9155 (not sigma), median
# -0.3294, mode 1, P(X <= 1) = 0.8 (not the
# symmetric 0.5), P(X <= 3) = 0.9882, P(X > 3) =
# 0.0118, density at mu 0.2828.
EVIDENCE = ("Asymmetric Laplace distribution with mu = 1, "
            "sigma = 2 and kappa = 2, "
            "so the mean is 1.")
WRONG = EVIDENCE
RIGHT = ("Asymmetric Laplace distribution with mu = 1, "
         "sigma = 2 and kappa = 2, "
         "P(X <= 1) = 0.8, "
         "P(X <= 3) = 0.9882, P(X > 3) = 0.0118, "
         "mean = -1.1213, variance = 8.5, "
         "standard deviation = 2.9155, "
         "median = -0.3294, mode = 1.")
REQUEST = "What is the asymmetric Laplace mean?"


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
            for f in extract_asymmetric_laplace(text)]


def test_grounded_mu_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_asymmetric_laplace(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "mu quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Greek parameters; kappa = 1 reduces to the
    # symmetric Laplace with b = sigma/sqrt(2):
    # variance sigma^2 = 4, sd sigma = 2.
    assert _kinds(
        "Asymmetric Laplace variable with μ = 1, "
        "σ = 2 and κ = 1, "
        "mean = 1, median = 1, mode = 1, "
        "variance = 4, standard deviation = 2, "
        "P(X <= 1) = 0.5, P(X <= 3) = 0.8784."
    ) == [None] * 7
    # kappa < 1 tilts the other way: mean and
    # median sit above mu, P(X <= mu) = 0.2.
    assert _kinds(
        "Asymmetric Laplace distributed with mu = 1, "
        "sigma = 2 and kappa = 0.5, "
        "mean = 3.1213, median = 2.3294, mode = 1, "
        "variance = 8.5, P(X <= 1) = 0.2."
    ) == [None] * 5
    # Symmetric 0.5 split, density as point
    # probability, wrong tail.
    found = extract_asymmetric_laplace(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, "
        "P(X <= 1) = 0.5, P(X = 1) = 0.2828, "
        "P(X > 3) = 0.9882.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "symmetric 0.5 split" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    # Sigma^2 as variance, sigma as sd, mu as
    # median, kappa as mean/median/mode.
    found = extract_asymmetric_laplace(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, variance = 4.")
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "sigma^2 quoted as the variance" in found[0]["detail"]
    found = extract_asymmetric_laplace(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, "
        "standard deviation = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_standard_deviation"]
    assert "sigma quoted as the sd" in found[0]["detail"]
    found = extract_asymmetric_laplace(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, median = 1.")
    assert [f["kind"] for f in found] == ["wrong_median"]
    assert "mu quoted as the median" in found[0]["detail"]
    for claim, kind in (("mean = 2", "wrong_mean"),
                        ("median = 2", "wrong_median"),
                        ("mode = 2", "wrong_mode")):
        found = extract_asymmetric_laplace(
            "Asymmetric Laplace distribution with mu = 1, "
            f"sigma = 2 and kappa = 2, {claim}.")
        assert [f["kind"] for f in found] == [kind]
        assert "kappa quoted as the" in found[0]["detail"]


def test_invalid_and_not_parsed():
    assert _kinds(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 0 and kappa = 2, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = -2, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, "
        "P(X <= 3) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, "
        "variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, "
        "standard deviation = -1."
    ) == ["invalid_configuration"]
    # Bare AsymmetricLaplace(...), plain Laplace,
    # missing kappa and conditional sentences
    # not parsed.
    assert _kinds(
        "AsymmetricLaplace(1, 2, 2): mean = 1.") == []
    assert _kinds(
        "Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, mean = 1.") == []
    assert _kinds(
        "Asymmetric Laplace distribution with mu = 1 "
        "and sigma = 2, mean = 1.") == []
    assert _kinds(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2 given "
        "that it rained, mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = asymmetric_laplace(traces)
    assert report["verdict"] == "errors_found"
    assert report["asymmetric_laplace_claims_checked"] == 9
    assert report["asymmetric_laplace_claims_correct"] == 8
    assert report["asymmetric_laplace_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert asymmetric_laplace(traces, tag="stats")[
        "total_traces"] == 1
    empty = asymmetric_laplace([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_asymmetric_laplace_claims"
    assert empty["asymmetric_laplace_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/asymmetric-laplace").json()
        assert "asymmetric_laplace_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, "
        "P(X <= 3) = 98.82%.") == [None]
    assert _kinds(
        "Asymmetric Laplace distribution with mu = 1, "
        "sigma = 2 and kappa = 2, "
        "mean is about -1.12.") == [None]
