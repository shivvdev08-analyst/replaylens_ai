"""Skew-normal audit: xi is not the mean."""
from fastapi.testclient import TestClient

from app import __version__
from app.skew_normal import (
    skew_normal, extract_skew_normal)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Skew-normal xi = 1, omega = 2, alpha = 4:
# delta = 0.9701, mean 2.5481 (not xi = 1),
# variance 1.6033 (not omega^2 = 4),
# sd 1.2662 (not omega = 2), skewness
# 0.7844 (not alpha = 4, not delta),
# P(X <= 1) = 0.0780 (not plain-normal 0.5),
# P(X <= 3) = 0.6827 (not Phi(1) = 0.8413),
# P(X > 3) = 0.3173. Median/mode have no
# closed form and are not checked.
EVIDENCE = ("Skew-normal distribution with xi = 1, "
            "omega = 2 and alpha = 4, so the mean is 1.")
WRONG = EVIDENCE
RIGHT = ("Skew-normal distribution with xi = 1, "
         "omega = 2 and alpha = 4, "
         "P(X <= 1) = 0.0780, "
         "P(X <= 3) = 0.6827, P(X > 3) = 0.3173, "
         "mean = 2.5481, variance = 1.6033, "
         "standard deviation = 1.2662, "
         "skewness = 0.7844.")
REQUEST = "What is the skew-normal mean?"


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
            for f in extract_skew_normal(text)]


def test_grounded_location_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_skew_normal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "xi quoted as the mean" in found[0]["detail"]


def test_correct_all_seven_and_traps():
    assert _kinds(RIGHT) == [None] * 7
    # Greek letters and "skewed normal"
    # state it too; alpha below 0 shifts
    # the mean below xi and flips the
    # skewness sign.
    assert _kinds(
        "Skewed normal variable with ξ = 1, "
        "ω = 2 and α = -4, mean = -0.5481, "
        "skewness = -0.7844, P(X <= 1) = 0.9220."
    ) == [None, None, None]
    # Median/mode claims are not checked
    # (no closed form).
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, median = 1, "
        "mode = 1.") == []
    # Plain-normal midpoint and CDF, density
    # as point probability, delta as skewness.
    found = extract_skew_normal(
        "Skew normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, "
        "P(X <= 1) = 0.5, P(X <= 3) = 0.8413, "
        "P(X = 3) = 0.2420, skewness = 0.9701.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability", "wrong_skewness"]
    details = " ".join(f["detail"] for f in found)
    assert "xi were the midpoint" in details
    assert "plain-normal CDF" in details
    assert "density quoted as a point" in details
    assert "delta quoted as the skewness" in details
    # xi as mean, omega^2 as variance, omega
    # as sd, alpha as skewness.
    found = extract_skew_normal(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, "
        "mean = 1, variance = 4, "
        "standard deviation = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation"]
    details = " ".join(f["detail"] for f in found)
    assert "omega^2 quoted as the variance" in details
    assert "omega quoted as the sd" in details
    found = extract_skew_normal(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 0.5, skewness = 0.5.")
    assert [f["kind"] for f in found] == ["wrong_skewness"]
    assert "alpha quoted as the skewness" in found[0]["detail"]


def test_invalid_and_not_parsed():
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 0 and alpha = 4, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, P(X <= 3) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, "
        "standard deviation = -1."
    ) == ["invalid_configuration"]
    # Skewness is bounded by about +/-0.995,
    # so alpha = 4 quoted as skewness is
    # impossible, not just wrong.
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, skewness = 4."
    ) == ["invalid_configuration"]
    # A negative mean is possible (alpha < 0
    # shifts it below xi), so it is wrong,
    # not invalid, here.
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, mean = -1."
    ) == ["wrong_mean"]
    # Bare SkewNormal(...), a plain normal,
    # lognormal, missing alpha and
    # conditional sentences not parsed.
    assert _kinds(
        "SkewNormal(1, 2, 4): mean = 1.") == []
    assert _kinds(
        "Normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, mean = 1.") == []
    assert _kinds(
        "Lognormal distribution with xi = 1, "
        "omega = 2 and alpha = 4, mean = 1.") == []
    assert _kinds(
        "Skew-normal distribution with xi = 1 "
        "and omega = 2, mean = 1.") == []
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4 given that it "
        "rained, mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = skew_normal(traces)
    assert report["verdict"] == "errors_found"
    assert report["skew_normal_claims_checked"] == 8
    assert report["skew_normal_claims_correct"] == 7
    assert report["skew_normal_error_rate"] == 0.125
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert skew_normal(traces, tag="stats")[
        "total_traces"] == 1
    empty = skew_normal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_skew_normal_claims"
    assert empty["skew_normal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/skew-normal").json()
        assert "skew_normal_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, "
        "P(X <= 3) = 68.27%.") == [None]
    assert _kinds(
        "Skew-normal distribution with xi = 1, "
        "omega = 2 and alpha = 4, "
        "mean is about 2.5.") == [None]
