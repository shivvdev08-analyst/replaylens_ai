"""Censored normal audit: clamp, not discard."""
from fastapi.testclient import TestClient

from app import __version__
from app.censored_normal import (
    censored_normal, extract_censored_normal)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Censored normal mu = 1, sigma = 2 on [0, 4]:
# atoms P(X = 0) = 0.3085, P(X = 4) = 0.0668,
# mean 1.3370 (not uncensored mu = 1, not
# truncated mean 1.7125), variance 1.8136
# (not sigma^2 = 4, not truncated 1.1210),
# sd 1.3467, median 1, P(X <= 2) = 0.6915
# (plain Phi(0.5); censoring does not
# renormalise), P(X > 2) = 0.3085.
EVIDENCE = ("Censored normal distribution with mu = 1 "
            "and sigma = 2 on [0, 4], so the mean is 1.")
WRONG = EVIDENCE
RIGHT = ("Censored normal distribution with mu = 1 "
         "and sigma = 2 on [0, 4], "
         "P(X = 0) = 0.3085, P(X = 4) = 0.0668, "
         "P(X <= 2) = 0.6915, P(X > 2) = 0.3085, "
         "mean = 1.3370, variance = 1.8136, "
         "standard deviation = 1.3467, "
         "median = 1.")
REQUEST = "What is the censored normal mean?"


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
            for f in extract_censored_normal(text)]


def test_grounded_uncensored_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_censored_normal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "uncensored normal mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Greek letters and "between a and b" state
    # the bounds too; mu outside the bounds
    # clamps the median to the nearest bound
    # and piles most mass onto it.
    assert _kinds(
        "Censored normal variable with μ = 5 "
        "and σ = 2 between 0 and 4, median = 4, "
        "P(X = 4) = 0.6915.") == [None, None]
    assert _kinds(
        "Censored normal distribution with mu = 5 "
        "and sigma = 2, lower bound 0, "
        "upper bound 4, median = 2.") == ["wrong_median"]
    # Zero atom at a bound, truncated CDF,
    # truncated mean/variance quoted.
    found = extract_censored_normal(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], "
        "P(X = 0) = 0, P(X <= 2) = 0.6130, "
        "mean = 1.7125, variance = 1.1210.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_mean", "wrong_variance"]
    details = " ".join(f["detail"] for f in found)
    assert "bound carries an atom" in details
    assert "truncated-normal CDF" in details
    assert "truncated normal mean" in details
    assert "truncated normal variance" in details
    # mu as mean, sigma^2 as variance, sigma
    # as sd, bounds midpoint as median.
    found = extract_censored_normal(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], "
        "mean = 1, variance = 4, "
        "standard deviation = 2, median = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation", "wrong_median"]
    details = " ".join(f["detail"] for f in found)
    assert "uncensored normal variance" in details
    assert "midpoint of the bounds" in details


def test_invalid_and_not_parsed():
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 0 on [0, 4], median = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [4, 0], median = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], median = 5."
    ) == ["invalid_configuration"]
    # Bare CensoredNormal(...), missing bounds,
    # a plain normal and conditional sentences
    # not parsed.
    assert _kinds(
        "CensoredNormal(1, 2, 0, 4): mean = 1.") == []
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2, mean = 1.") == []
    assert _kinds(
        "Normal distribution with mu = 1 "
        "and sigma = 2, mean = 1.") == []
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], mean = 1.") == []
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4] given that it "
        "rained, mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = censored_normal(traces)
    assert report["verdict"] == "errors_found"
    assert report["censored_normal_claims_checked"] == 9
    assert report["censored_normal_claims_correct"] == 8
    assert report["censored_normal_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert censored_normal(traces, tag="stats")[
        "total_traces"] == 1
    empty = censored_normal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_censored_normal_claims"
    assert empty["censored_normal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/censored-normal").json()
        assert "censored_normal_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], "
        "P(X <= 2) = 69.15%.") == [None]
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], "
        "mean is about 1.40.") == [None]
