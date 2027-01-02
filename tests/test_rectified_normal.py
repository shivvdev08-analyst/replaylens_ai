"""Rectified normal audit: clamp at 0, not fold."""
from fastapi.testclient import TestClient

from app import __version__
from app.rectified_normal import (
    rectified_normal, extract_rectified_normal)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Rectified normal mu = 1, sigma = 2:
# atom P(X = 0) = 0.3085, mean 1.3956
# (not unrectified mu = 1, not folded
# mean 1.7912, not half-normal 1.5958),
# variance 2.2138 (not sigma^2 = 4),
# sd 1.4879, median 1, P(X <= 2) = 0.6915
# (plain Phi(0.5); rectification does not
# renormalise), P(X > 2) = 0.3085.
EVIDENCE = ("Rectified normal distribution with mu = 1 "
            "and sigma = 2, so the mean is 1.")
WRONG = EVIDENCE
RIGHT = ("Rectified normal distribution with mu = 1 "
         "and sigma = 2, "
         "P(X = 0) = 0.3085, "
         "P(X <= 2) = 0.6915, P(X > 2) = 0.3085, "
         "mean = 1.3956, variance = 2.2138, "
         "standard deviation = 1.4879, "
         "median = 1.")
REQUEST = "What is the rectified normal mean?"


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
            for f in extract_rectified_normal(text)]


def test_grounded_unrectified_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_rectified_normal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "unrectified normal mean" in found[0]["detail"]


def test_correct_all_seven_and_traps():
    assert _kinds(RIGHT) == [None] * 7
    # Greek letters and "rectified Gaussian"
    # state it too; mu below 0 puts most
    # mass at 0, so the median is 0.
    assert _kinds(
        "Rectified Gaussian variable with μ = -1 "
        "and σ = 2, median = 0, "
        "P(X = 0) = 0.6915, mean = 0.3956."
    ) == [None, None, None]
    assert _kinds(
        "Rectified normal distribution with mu = -1 "
        "and sigma = 2, median = 1.") == ["wrong_median"]
    # Zero atom at 0, truncated CDF,
    # folded mean quoted.
    found = extract_rectified_normal(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2, "
        "P(X = 0) = 0, P(X <= 2) = 0.5538, "
        "mean = 1.7912, variance = 1.7917.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_mean", "wrong_variance"]
    details = " ".join(f["detail"] for f in found)
    assert "carries an atom" in details
    assert "truncated-normal CDF" in details
    assert "folded normal mean" in details
    assert "folded normal variance" in details
    # mu as mean, sigma^2 as variance, sigma
    # as sd, half-normal mean.
    found = extract_rectified_normal(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2, "
        "mean = 1, variance = 4, "
        "standard deviation = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation"]
    details = " ".join(f["detail"] for f in found)
    assert "unrectified normal variance" in details
    found = extract_rectified_normal(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2, mean = 1.5958.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "half-normal mean" in found[0]["detail"]


def test_invalid_and_not_parsed():
    assert _kinds(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 0, median = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2, P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2, variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2, mean = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2, median = -1."
    ) == ["invalid_configuration"]
    # Bare RectifiedNormal(...), a plain
    # normal, folded/censored normal and
    # conditional sentences not parsed.
    assert _kinds(
        "RectifiedNormal(1, 2): mean = 1.") == []
    assert _kinds(
        "Normal distribution with mu = 1 "
        "and sigma = 2, mean = 1.") == []
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, mean = 1.") == []
    assert _kinds(
        "Censored normal distribution with mu = 1 "
        "and sigma = 2 on [0, 4], mean = 1.") == []
    assert _kinds(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2 given that it "
        "rained, mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = rectified_normal(traces)
    assert report["verdict"] == "errors_found"
    assert report["rectified_normal_claims_checked"] == 8
    assert report["rectified_normal_claims_correct"] == 7
    assert report["rectified_normal_error_rate"] == 0.125
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert rectified_normal(traces, tag="stats")[
        "total_traces"] == 1
    empty = rectified_normal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_rectified_normal_claims"
    assert empty["rectified_normal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/rectified-normal").json()
        assert "rectified_normal_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2, "
        "P(X <= 2) = 69.15%.") == [None]
    assert _kinds(
        "Rectified normal distribution with mu = 1 "
        "and sigma = 2, "
        "mean is about 1.40.") == [None]
