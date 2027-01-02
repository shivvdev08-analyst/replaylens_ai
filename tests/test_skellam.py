"""Skellam audit: variance adds."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.skellam import extract_skellam, skellam

# Skellam(mu1=5, mu2=3): difference of two
# Poisson counts; mean mu1-mu2 = 2, variance
# mu1+mu2 = 8 (not the difference 2), sd
# 2.8284, median = mode = 2, P(X=0) = 0.1131,
# P(X<0) = 0.1851, P(X<=0) = 0.2982.
EVIDENCE = ("Skellam distribution with mu1 = 5 "
            "and mu2 = 3, so the variance is 2.")
WRONG = EVIDENCE
RIGHT = ("Skellam distribution with mu1 = 5 "
         "and mu2 = 3, P(X = 0) = 0.1131, "
         "P(X < 0) = 0.1851, P(X <= 0) = 0.2982, "
         "mean = 2, variance = 8, "
         "standard deviation = 2.8284, "
         "median = 2, mode = 2.")
REQUEST = "What is the Skellam variance?"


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
    return [f["kind"] for f in extract_skellam(text)]


def test_grounded_difference_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_skellam(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "variance is 8" in found[0]["detail"]
    assert "variances add" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Sum as mean, one count as variance,
    # sqrt(difference) as sd, wrong median/mode.
    found = extract_skellam(
        "Skellam-distributed with mu1 = 5 and "
        "mu2 = 3, mean = 8, variance = 5, "
        "standard deviation = 1.4142, "
        "median = 5, mode = 5.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "mu1 + mu2 quoted as the mean" in details
    assert "counts only the first" in details
    assert "sqrt(|mu1 - mu2|)" in details
    # Negative differences always possible;
    # <= includes the boundary point mass.
    found = extract_skellam(
        "Skellam distribution with mu1 = 5 and "
        "mu2 = 3, P(X < 0) = 0, P(X <= 0) = 0.1851.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    details = " ".join(f["detail"] for f in found)
    assert "support is every integer" in details
    assert "point mass at the boundary" in details
    # Flipped means: variance is still the sum.
    found = extract_skellam(
        "Skellam distribution with mu1 = 3 and "
        "mu2 = 5, mean = -2, variance = 2.")
    assert [f["kind"] for f in found] == [
        None, "wrong_variance"]
    assert "|mu1 - mu2|" in found[1]["detail"]


def test_equal_means_and_moments():
    # mu1 = mu2: mean 0 but variance 8, and
    # P(X < 0) = 0.4283, not 0.5 (mass at 0).
    assert _kinds(
        "Skellam distribution with mu1 = 4 and "
        "mu2 = 4, mean = 0, variance = 8, "
        "P(X < 0) = 0.4283, median = 0, mode = 0."
    ) == [None] * 5
    # Every moment exists.
    assert _kinds(
        "Skellam distribution with mu1 = 5 and "
        "mu2 = 3, mean is infinite, "
        "variance does not exist."
    ) == ["wrong_mean", "wrong_variance"]
    # Impossible configurations.
    assert _kinds(
        "Skellam distribution with mu1 = 0 and "
        "mu2 = 3, mean = -3."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Skellam distribution with mu1 = 5 and "
        "mu2 = 3, mode = 2.5."
    ) == ["invalid_configuration"]
    # Bare Skellam(5, 3), missing mu2 and
    # conditional sentences are not parsed.
    assert _kinds("Skellam(5, 3): variance = 2.") == []
    assert _kinds(
        "Skellam distribution with mu1 = 5, "
        "variance = 2.") == []
    assert _kinds(
        "Skellam distribution with mu1 = 5 and "
        "mu2 = 3 given that it rained, "
        "variance = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = skellam(traces)
    assert report["verdict"] == "errors_found"
    assert report["skellam_claims_checked"] == 9
    assert report["skellam_claims_correct"] == 8
    assert report["skellam_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert skellam(traces, tag="stats")[
        "total_traces"] == 1
    empty = skellam([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_skellam_claims"
    assert empty["skellam_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/skellam").json()
        assert "skellam_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Skellam distribution with mu1 = 5 and "
        "mu2 = 3, P(X >= 2) = 56.55%."
    ) == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Skellam distribution with mu1 = 5 and "
        "mu2 = 3, variance is about 8.4."
    ) == [None]
