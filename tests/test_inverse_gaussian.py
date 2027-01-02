"""Inverse Gaussian audit: mu is the
mean, not the median."""
from fastapi.testclient import TestClient

from app import __version__
from app.inverse_gaussian import (
    extract_inverse_gaussian, inverse_gaussian)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# IG(mu=4, lambda=16): mode = 2.7720, median =
# 3.5620 (no closed form), mean = mu = 4,
# variance = mu^3/lambda = 4, sd = 2,
# P(X <= 4) = 0.5944, P(X > 4) = 0.4056,
# f(4) = 0.1995.
EVIDENCE = ("Inverse gaussian distribution with "
            "mu = 4 and lambda = 16, so the "
            "median is 4.0.")
WRONG = EVIDENCE
RIGHT = ("Inverse gaussian distribution with "
         "mu = 4 and lambda = 16, P(X <= 4) = 0.5944, "
         "P(X > 4) = 0.4056, f(4) = 0.1995, "
         "mean = 4, variance = 4, "
         "standard deviation = 2, "
         "median = 3.5620, mode = 2.7720.")
REQUEST = "What is the inverse gaussian median?"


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
            for f in extract_inverse_gaussian(text)]


def test_grounded_mu_as_median_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_inverse_gaussian(WRONG)
    assert [f["kind"] for f in found] == ["wrong_median"]
    assert "mu quoted as the median" \
        in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Variance = mu/lambda, sd = sqrt(mu/lambda),
    # mode = mu, mean = 1/mu.
    found = extract_inverse_gaussian(
        "Inverse gaussian distribution with mu = 4 "
        "and lambda = 16, variance = 0.25, "
        "standard deviation = 0.5, mode = 4.0, "
        "mean = 0.25.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation", "wrong_mode"]
    assert "1/mu quoted as the mean" \
        in found[0]["detail"]
    assert "mu/lambda quoted as the variance" \
        in found[1]["detail"]
    # Density as point probability, mu as median
    # (P(X <= mu) = 0.5), mass below 0.
    found = extract_inverse_gaussian(
        "Inverse gaussian distribution with mu = 4 "
        "and lambda = 16, P(X = 4) = 0.1995, "
        "P(X <= 4) = 0.5, P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "not the median" in found[1]["detail"]
    assert "hitting time is positive" \
        in found[2]["detail"]


def test_variants_and_invalid():
    assert _kinds(
        "Wald-distributed with μ = 4 and "
        "λ = 16, median = 3.5620, "
        "P(X <= 4) = 59.44%, variance = 4."
    ) == [None, None, None]
    # Large lambda/mu: near-Gaussian, CDF stable
    # (exp(2 lambda/mu) would overflow naively).
    assert _kinds(
        "Inverse gaussian distribution with mu = 1 "
        "and lambda = 100, mean = 1, "
        "variance = 0.01, median = 0.9950, "
        "mode = 0.9851."
    ) == [None, None, None, None]
    assert _kinds(
        "Inverse gaussian distribution with mu = -4 "
        "and lambda = 16, median = 4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Inverse gaussian distribution with mu = 4 "
        "and lambda = 0, median = 4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Inverse gaussian distribution with mu = 4 "
        "and lambda = 16, variance = -4."
    ) == ["invalid_configuration"]
    # Bare pair, missing lambda, plain gaussian
    # and conditional sentences are not parsed.
    assert _kinds("IG(4, 16): median = 4.") == []
    assert _kinds(
        "Inverse gaussian distribution with mu = 4, "
        "median = 4.") == []
    assert _kinds(
        "Gaussian distribution with mu = 4 and "
        "lambda = 16, median = 4.") == []
    assert _kinds(
        "Inverse gaussian distribution with mu = 4 "
        "and lambda = 16 given that it rained, "
        "median = 4.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = inverse_gaussian(traces)
    assert report["verdict"] == "errors_found"
    assert report["inverse_gaussian_claims_checked"] == 9
    assert report["inverse_gaussian_claims_correct"] == 8
    assert report["inverse_gaussian_error_rate"] == 0.111
    assert report["by_kind"]["wrong_median"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert inverse_gaussian(traces, tag="stats")[
        "total_traces"] == 1
    empty = inverse_gaussian([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_inverse_gaussian_claims"
    assert empty["inverse_gaussian_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/inverse-gaussian").json()
        assert "inverse_gaussian_claims_checked" in body
        assert "wrong_median" in body["by_kind"]


def test_density_and_approx():
    # Density at 0 is 0, not the peak;
    # f(4) is not the CDF value.
    found = extract_inverse_gaussian(
        "Inverse gaussian distribution with mu = 4 "
        "and lambda = 16, density at 0 = 0.2634, "
        "f(4) = 0.5944.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "peak density quoted at x = 0" \
        in found[1]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Inverse gaussian distribution with mu = 4 "
        "and lambda = 16, median is about 3.7."
    ) == [None]
