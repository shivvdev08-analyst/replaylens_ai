"""Truncated normal audit: N(mu, sigma^2) on [a, b]."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.truncated_normal import (
    extract_truncated_normal, truncated_normal)

# Truncated normal mu = 1, sigma = 2 on [0, 4]:
# Z = 0.6247, mean 1.7125 (not untruncated
# mu = 1), variance 1.1210 (not sigma^2 = 4),
# sd 1.0588, median 1.6155 (not mu), mode 1,
# P(X <= 2) = 0.6130 (not Phi(0.5) = 0.6915),
# P(X > 2) = 0.3870, density at mu is 0.3193
# but P(X = 1) = 0.
EVIDENCE = ("Truncated normal distribution with mu = 1 "
            "and sigma = 2 on [0, 4], so the mean is 1.")
WRONG = EVIDENCE
RIGHT = ("Truncated normal distribution with mu = 1 "
         "and sigma = 2 on [0, 4], "
         "P(X <= 2) = 0.6130, "
         "P(X > 2) = 0.3870, P(X = 1) = 0, "
         "mean = 1.7125, variance = 1.1210, "
         "standard deviation = 1.0588, "
         "median = 1.6155, mode = 1.")
REQUEST = "What is the truncated normal mean?"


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
            for f in extract_truncated_normal(text)]


def test_grounded_untruncated_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_truncated_normal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "untruncated normal mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Greek letters and "between a and b" state
    # the bounds too; mu outside the bounds
    # clamps the mode to the nearest bound.
    assert _kinds(
        "Truncated normal variable with μ = 5 "
        "and σ = 2 between 0 and 4, mode = 4.") == [None]
    assert _kinds(
        "Truncated normal distribution with mu = 5 "
        "and sigma = 2, lower bound 0, "
        "upper bound 4, mode = 2.") == ["wrong_mode"]
    # Density as point probability, CDF without
    # renormalising, wrong tail.
    found = extract_truncated_normal(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], "
        "P(X = 1) = 0.3193, "
        "P(X <= 2) = 0.6915, P(X > 2) = 0.6130.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "density quoted" in details
    assert "untruncated CDF" in details
    assert "wrong tail" in details
    # mu as mean/median, sigma^2 as variance,
    # sigma as sd, bounds midpoint as mode.
    found = extract_truncated_normal(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], "
        "mean = 1, variance = 4, "
        "standard deviation = 2, "
        "median = 1, mode = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "untruncated normal variance" in details
    assert "midpoint of the bounds" in details


def test_invalid_and_not_parsed():
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 0 on [0, 4], median = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [4, 0], median = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], median = 5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], mode = -1."
    ) == ["invalid_configuration"]
    # Bare TruncatedNormal(...), missing bounds,
    # a plain normal and conditional sentences
    # not parsed.
    assert _kinds(
        "TruncatedNormal(1, 2, 0, 4): mean = 1.") == []
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2, mean = 1.") == []
    assert _kinds(
        "Normal distribution with mu = 1 "
        "and sigma = 2, mean = 1.") == []
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4] given that it "
        "rained, mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = truncated_normal(traces)
    assert report["verdict"] == "errors_found"
    assert report["truncated_normal_claims_checked"] == 9
    assert report["truncated_normal_claims_correct"] == 8
    assert report["truncated_normal_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert truncated_normal(traces, tag="stats")[
        "total_traces"] == 1
    empty = truncated_normal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_truncated_normal_claims"
    assert empty["truncated_normal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/truncated-normal").json()
        assert "truncated_normal_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], "
        "P(X <= 2) = 61.30%.") == [None]
    assert _kinds(
        "Truncated normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], "
        "median is about 1.65.") == [None]
