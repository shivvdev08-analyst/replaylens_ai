"""Logarithmic audit: multiply by c."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.logarithmic import extract_logarithmic, logarithmic
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Logarithmic p = 0.5: c = -1/ln(0.5) =
# 1.4427, P(X=1) = c p = 0.7213 (not p),
# P(X=2) = 0.1803, P(X<=2) = 0.9017,
# mean c p/(1-p) = 1.4427 (not geometric
# p/(1-p) = 1), variance 0.804 (not the
# mean, not E[X^2] = 2.8854), sd 0.8967,
# median/mode 1. p = 0.9: P(X=1) = 0.3909
# < 0.5 so median 2, mean 3.9087.
EVIDENCE = ("Logarithmic distribution with "
            "p = 0.5, so the mean is 1.")
WRONG = EVIDENCE
RIGHT = ("Logarithmic distribution with p = 0.5, "
         "P(X = 1) = 0.7213, P(X <= 2) = 0.9017, "
         "mean = 1.4427, variance = 0.804, "
         "standard deviation = 0.8967, "
         "median = 1, mode = 1.")
REQUEST = "What is the logarithmic mean?"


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
    return [f["kind"] for f in extract_logarithmic(text)]


def test_grounded_geometric_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_logarithmic(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "1.44269" in found[0]["detail"]
    assert "p/(1 - p) quoted" in found[0]["detail"]


def test_correct_all_seven_and_traps():
    assert _kinds(RIGHT) == [None] * 7
    assert _kinds(
        "Log-series distribution with p = 0.5, "
        "P(X = 1) = 0.7213, P(X = 0) = 0, "
        "median = 1, mode = 1.") == [None] * 4
    # p = 0.9: P(X=1) = 0.3909 < 0.5, so the
    # median moves to 2; the mode stays 1.
    assert _kinds(
        "Logarithmic variable with p = 0.9, "
        "P(X = 1) = 0.3909, mean = 3.9087, "
        "median = 2, mode = 1.") == [None] * 4
    # Unnormalised p^k/k, dropped boundary,
    # complement tail.
    found = extract_logarithmic(
        "Logarithmic distribution with p = 0.5, "
        "P(X = 2) = 0.125, P(X <= 2) = 0.7213, "
        "P(X > 1) = 0.7213.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "unnormalised" in details
    assert "point mass at the boundary" in details
    assert "wrong tail" in details
    # Geometric mean, mean-as-variance,
    # sqrt(E[X^2]) sd, median, mode.
    found = extract_logarithmic(
        "Logarithmic distribution with p = 0.5, "
        "mean = 2, variance = 1.4427, "
        "standard deviation = 1.6987, "
        "median = 2, mode = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "1/(1 - p) quoted" in details
    assert "Poisson" in details
    assert "mode is 1" in details


def test_finite_moments_and_invalid():
    # p^k decays exponentially: infinite is
    # always wrong, unlike Zipf.
    assert _kinds(
        "Logarithmic distribution with p = 0.5, "
        "mean is infinite, variance is infinite."
    ) == ["wrong_mean", "wrong_variance"]
    # Impossible configurations.
    assert _kinds(
        "Logarithmic distribution with p = 1, "
        "mean = 2.") == ["invalid_configuration"]
    assert _kinds(
        "Logarithmic distribution with p = 0, "
        "mean = 2.") == ["invalid_configuration"]
    assert _kinds(
        "Logarithmic distribution with p = 0.5, "
        "P(X = 1) = 1.5.") == ["invalid_configuration"]
    assert _kinds(
        "Logarithmic distribution with p = 0.5, "
        "variance = -1.") == ["invalid_configuration"]
    assert _kinds(
        "Logarithmic distribution with p = 0.5, "
        "mode = 1.5.") == ["invalid_configuration"]
    # Bare Logarithmic(0.5), missing p and
    # conditional sentences not parsed.
    assert _kinds("Logarithmic(0.5): mean = 1.") == []
    assert _kinds(
        "Logarithmic distribution, mean = 1.") == []
    assert _kinds(
        "Logarithmic distribution with p = 0.5 "
        "given that it rained, mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = logarithmic(traces)
    assert report["verdict"] == "errors_found"
    assert report["logarithmic_claims_checked"] == 8
    assert report["logarithmic_claims_correct"] == 7
    assert report["logarithmic_error_rate"] == 0.125
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert logarithmic(traces, tag="stats")[
        "total_traces"] == 1
    empty = logarithmic([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_logarithmic_claims"
    assert empty["logarithmic_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/logarithmic").json()
        assert "logarithmic_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Logarithmic distribution with p = 0.5, "
        "P(X = 1) = 72.13%.") == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Logarithmic distribution with p = 0.5, "
        "mean is about 1.5.") == [None]
