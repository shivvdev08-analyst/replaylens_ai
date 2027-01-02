"""Rademacher audit: variance 4p(1-p)."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.rademacher import extract_rademacher, rademacher

# Rademacher(p=0.7): X=+1 w.p. 0.7, X=-1 w.p. 0.3;
# mean 2p-1 = 0.4, variance 4p(1-p) = 0.84
# (not the Bernoulli p(1-p) = 0.21), sd 0.9165,
# median = mode = +1, P(X=1) = 0.7,
# P(X=-1) = P(X<=0) = 0.3.
EVIDENCE = ("Rademacher distribution with p = 0.7, "
            "so the variance is 0.21.")
WRONG = EVIDENCE
RIGHT = ("Rademacher distribution with p = 0.7, "
         "P(X = 1) = 0.7, P(X = -1) = 0.3, "
         "P(X <= 0) = 0.3, mean = 0.4, "
         "variance = 0.84, "
         "standard deviation = 0.9165, "
         "median = 1, mode = 1.")
REQUEST = "What is the Rademacher variance?"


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
    return [f["kind"] for f in extract_rademacher(text)]


def test_grounded_bernoulli_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_rademacher(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "0.84" in found[0]["detail"]
    assert "Bernoulli variance" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # p as mean, Bernoulli sd (half), mean as
    # median, wrong mode.
    found = extract_rademacher(
        "Rademacher-distributed with p = 0.7, "
        "mean = 0.7, standard deviation = 0.4583, "
        "median = 0.4, mode = -1.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "p quoted as the mean" in details
    assert "Bernoulli sd" in details
    assert "mean value quoted as the median" in details
    # Fair-case traps at p != 0.5: mean 0,
    # variance 1, median/mode 0.
    found = extract_rademacher(
        "Rademacher distribution with p = 0.7, "
        "mean = 0, variance = 1, median = 0, "
        "mode = 0.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_median", "invalid_configuration"]
    details = " ".join(f["detail"] for f in found)
    assert "0 quoted as the mean" in details
    assert "1 quoted as the variance" in details
    assert "0 quoted as the median" in details
    assert "0 quoted as the mode" in details
    # Wrong tail and fair-coin probability.
    found = extract_rademacher(
        "Rademacher distribution with p = 0.7, "
        "P(X = 1) = 0.5, P(X <= 0) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "fair" in found[0]["detail"]
    assert "fair" in found[1]["detail"]


def test_fair_coin_and_bounded_moments():
    # p=0.5: mean 0, variance and sd peak at 1,
    # any point in [-1,1] is a median, both
    # outcomes are modes.
    assert _kinds(
        "Rademacher distribution with p = 0.5, "
        "mean = 0, variance = 1, "
        "standard deviation = 1, median = 0, "
        "mode = -1, P(X = 1) = 0.5."
    ) == [None] * 6
    assert _kinds(
        "Rademacher variable with p = 0.3, "
        "mean = -0.4, variance = 0.84, "
        "median = -1, mode = -1."
    ) == [None] * 4
    # Bounded support: infinite moments always wrong.
    assert _kinds(
        "Rademacher distribution with p = 0.7, "
        "mean is infinite, variance does not exist."
    ) == ["wrong_mean", "wrong_variance"]
    # Impossible summaries / configurations.
    assert _kinds(
        "Rademacher distribution with p = 0.7, "
        "variance = 1.4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rademacher distribution with p = 1.3, mean = 0.4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rademacher distribution with p = 0.7, mode = 0.4."
    ) == ["invalid_configuration"]
    # Bare Rademacher(p), missing p and conditional
    # sentences are not parsed.
    assert _kinds("Rademacher(0.7): variance = 0.21.") == []
    assert _kinds(
        "Rademacher distribution, variance = 0.21.") == []
    assert _kinds(
        "Rademacher distribution with p = 0.7 given "
        "that it rained, variance = 0.21.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = rademacher(traces)
    assert report["verdict"] == "errors_found"
    assert report["rademacher_claims_checked"] == 9
    assert report["rademacher_claims_correct"] == 8
    assert report["rademacher_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert rademacher(traces, tag="stats")[
        "total_traces"] == 1
    empty = rademacher([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_rademacher_claims"
    assert empty["rademacher_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/rademacher").json()
        assert "rademacher_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]


def test_point_mass_outside_support_and_approx():
    # Only -1 and +1 carry mass; 0 carries none.
    assert _kinds(
        "Rademacher distribution with p = 0.7, "
        "P(X = 0) = 0, P(X >= 1) = 70%."
    ) == [None, None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Rademacher distribution with p = 0.7, "
        "variance is about 0.88."
    ) == [None]
