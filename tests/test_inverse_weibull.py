"""Inverse Weibull audit: not plain Weibull."""
from fastapi.testclient import TestClient

from app import __version__
from app.inverse_weibull import (
    extract_inverse_weibull, inverse_weibull)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Inverse Weibull shape c, scale lambda (density
# (c/lambda)*(lambda/x)^(c+1)*exp(-(lambda/x)^c),
# CDF 1 - exp(-(lambda/x)^c), x > 0; moments
# verified by numerical integration of the
# density against lambda^k*Gamma(1-k/c)).
# c = 2, lambda = 1: mean Gamma(0.5) = sqrt(pi)
# = 1.7725 (not the plain Weibull mean
# Gamma(1.5) = 0.8862), median 1/sqrt(ln2) =
# 1.2011 (not 0.8326), mode sqrt(2/3) = 0.8165
# (not sqrt(1/2) = 0.7071), P(X <= 2) =
# 1 - exp(-0.25) = 0.2212 (not the Weibull CDF
# 1 - exp(-4) = 0.9817), P(X > 2) = 0.7788
# (not exp(-4) = 0.0183), density at 2 is
# 0.1947, variance/skewness do not exist.
# c = 4, lambda = 1: mean 1.2254 (not Weibull
# 0.9064), variance 0.2708 (not 0.0647), sd
# 0.5204 (not 0.2543), median 1.0960 (not
# 0.9124), mode 0.9457 (not 0.9306), skewness
# 5.6051 (not Weibull -0.0872), P(X <= 2) =
# 0.0606, P(X > 2) = 0.9394. c = 3, lambda = 2:
# mean 2.7082, variance 3.3812, sd 1.8388,
# median 2.2599, mode 1.8171, skewness does
# not exist. c = 1: mean does not exist.
EVIDENCE = ("Inverse Weibull distribution with "
            "shape c = 2 and scale lambda = 1, "
            "so the mean is 0.8862.")
WRONG = EVIDENCE
RIGHT = ("Inverse Weibull distribution with "
         "shape c = 4 and scale lambda = 1, "
         "P(X <= 2) = 0.0606, "
         "P(X > 2) = 0.9394, "
         "mean = 1.2254, variance = 0.2708, "
         "standard deviation = 0.5204, "
         "median = 1.0960, mode = 0.9457, "
         "skewness = 5.6051.")
REQUEST = "What is the inverse Weibull mean?"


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
            for f in extract_inverse_weibull(text)]


def test_grounded_weibull_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_inverse_weibull(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "plain Weibull mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # "shape parameter c" / "scale parameter
    # lambda" wording; c = 3 has variance but
    # no skewness.
    assert _kinds(
        "Inverse Weibull variable with shape "
        "parameter c = 3 and scale parameter "
        "lambda = 2, mean = 2.7082, "
        "variance = 3.3812, "
        "standard deviation = 1.8388, "
        "median = 2.2599, mode = 1.8171."
    ) == [None] * 5
    # Weibull CDF, Weibull survival, density as
    # point probability, wrong tail.
    found = extract_inverse_weibull(
        "Inverse Weibull distribution with "
        "shape c = 2 and scale lambda = 1, "
        "P(X <= 2) = 0.9817, P(X > 2) = 0.0183, "
        "P(X = 2) = 0.1947, P(X <= 2) = 0.7788.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 4
    details = " ".join(f["detail"] for f in found)
    assert "plain Weibull CDF" in details
    assert "plain Weibull survival" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    cases = [
        ("mean = 1.7725, median = 1.2011, "
         "mode = 0.8165", None),
        ("mean = 0.8862", "plain Weibull mean"),
        ("mean = 1", "scale lambda quoted as the mean"),
        ("mean = 0.8165", "mode quoted as the mean"),
        ("mean = 1.2011", "median quoted as the mean"),
        ("median = 0.8326", "plain Weibull median"),
        ("median = 1.7725", "mean quoted as the median"),
        ("mode = 0.7071", "plain Weibull mode"),
        ("mode = 1.7725", "mean quoted as the mode"),
        ("mode = 1.2011", "median quoted as the mode"),
    ]
    for claim, trap in cases:
        found = extract_inverse_weibull(
            "Inverse Weibull distribution with "
            f"shape c = 2 and scale lambda = 1, {claim}.")
        if trap is None:
            assert [f["kind"] for f in found] == [None] * 3
        else:
            assert len(found) == 1
            assert found[0]["kind"] is not None
            assert trap in found[0]["detail"], claim
    cases = [
        ("variance = 0.0647", "plain Weibull variance"),
        ("variance = 0.5204",
         "standard deviation quoted as the variance"),
        ("standard deviation = 0.2543",
         "plain Weibull sd"),
        ("standard deviation = 0.2708",
         "variance quoted as the sd"),
        ("skewness = -0.0872",
         "plain Weibull skewness"),
        ("skewness = 0", "zero skewness quoted"),
    ]
    for claim, trap in cases:
        found = extract_inverse_weibull(
            "Inverse Weibull distribution with "
            f"shape c = 4 and scale lambda = 1, {claim}.")
        assert len(found) == 1
        assert found[0]["kind"] is not None
        assert trap in found[0]["detail"], claim


def test_undefined_moments():
    # Mean needs c > 1, variance/sd c > 2,
    # skewness c > 3 -- finite claims at or
    # below the thresholds are impossible.
    found = extract_inverse_weibull(
        "Inverse Weibull distribution with "
        "shape c = 1 and scale lambda = 1, "
        "mean = 1.")
    assert [f["kind"] for f in found] == [
        "invalid_configuration"]
    assert "mean does not exist" in found[0]["detail"]
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 0.8 and scale lambda = 1, "
        "mean = 1.25."
    ) == ["invalid_configuration"]
    found = extract_inverse_weibull(
        "Inverse Weibull distribution with "
        "shape c = 2 and scale lambda = 1, "
        "variance = 0.2146, "
        "standard deviation = 0.4633, "
        "skewness = 0.6311.")
    assert [f["kind"] for f in found] == [
        "invalid_configuration"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "variance does not exist" in details
    assert "sd does not exist" in details
    assert "skewness does not exist" in details
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 3 and scale lambda = 2, "
        "skewness = 1.5."
    ) == ["invalid_configuration"]


def test_invalid_and_not_parsed():
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 0 and scale lambda = 1, "
        "mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 2 and scale lambda = -1, "
        "mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 2 and scale lambda = 1, "
        "P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 4 and scale lambda = 1, "
        "variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds("InverseWeibull(2, 1): mean = 0.8862.") == []
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 2, mean = 0.8862.") == []
    assert _kinds(
        "Inverse Weibull distribution with "
        "c = 2 and lambda = 1, mean = 0.8862.") == []
    # Plain Weibull is not this audit's claim.
    assert _kinds(
        "Weibull distribution with shape c = 2 "
        "and scale lambda = 1, mean = 0.8862.") == []
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 2 and scale lambda = 1 "
        "given that it rained, mean = 0.8862.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = inverse_weibull(traces)
    assert report["verdict"] == "errors_found"
    assert report["inverse_weibull_claims_checked"] == 9
    assert report["inverse_weibull_claims_correct"] == 8
    assert report["inverse_weibull_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert inverse_weibull(traces, tag="stats")[
        "total_traces"] == 1
    empty = inverse_weibull([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_inverse_weibull_claims"
    assert empty["inverse_weibull_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/inverse-weibull").json()
        assert "inverse_weibull_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 2 and scale lambda = 1, "
        "P(X <= 2) = 22.12%."
    ) == [None]
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape c = 2 and scale lambda = 1, "
        "mean is about 1.77."
    ) == [None]
