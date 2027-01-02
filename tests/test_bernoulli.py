"""Bernoulli audit: variance p(1-p)."""
from fastapi.testclient import TestClient

from app import __version__
from app.bernoulli import bernoulli, extract_bernoulli
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Bernoulli(p=0.3): mean 0.3, variance 0.21
# (not p = 0.3), sd 0.4583, median = mode = 0,
# P(X=1) = 0.3, P(X=0) = P(X<=0) = 0.7.
EVIDENCE = ("Bernoulli distribution with p = 0.3, "
            "so the variance is 0.3.")
WRONG = EVIDENCE
RIGHT = ("Bernoulli distribution with p = 0.3, "
         "P(X = 1) = 0.3, P(X = 0) = 0.7, "
         "P(X <= 0) = 0.7, mean = 0.3, "
         "variance = 0.21, "
         "standard deviation = 0.4583, "
         "median = 0, mode = 0.")
REQUEST = "What is the Bernoulli variance?"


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
    return [f["kind"] for f in extract_bernoulli(text)]


def test_grounded_p_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_bernoulli(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "p quoted as the variance" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # 1-p mean, sqrt(p) sd, p as median, wrong mode.
    found = extract_bernoulli(
        "Bernoulli-distributed with p = 0.3, "
        "mean = 0.7, standard deviation = 0.5477, "
        "median = 0.3, mode = 1.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "1-p quoted as the mean" in details
    assert "sqrt(p) quoted as the sd" in details
    assert "p quoted as the median" in details
    # Wrong tail and fair-coin probability.
    found = extract_bernoulli(
        "Bernoulli distribution with p = 0.3, "
        "P(X = 1) = 0.7, P(X <= 0) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "wrong tail" in found[0]["detail"]
    assert "fair" in found[1]["detail"]


def test_fair_coin_and_bounded_moments():
    # p=0.5: variance peaks at 0.25, sd 0.5, any
    # point in [0,1] is a median, both outcomes
    # are modes.
    assert _kinds(
        "Bernoulli distribution with p = 0.5, "
        "mean = 0.5, variance = 0.25, "
        "standard deviation = 0.5, median = 0.5, "
        "mode = 1, P(X = 1) = 0.5."
    ) == [None] * 6
    assert _kinds(
        "Bernoulli trial with p = 0.8, mean = 0.8, "
        "variance = 0.16, median = 1, mode = 1."
    ) == [None] * 4
    # Bounded support: infinite moments always wrong.
    assert _kinds(
        "Bernoulli distribution with p = 0.3, "
        "mean is infinite, variance does not exist."
    ) == ["wrong_mean", "wrong_variance"]
    # Impossible summaries / configurations.
    assert _kinds(
        "Bernoulli distribution with p = 0.3, "
        "variance = 0.4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Bernoulli distribution with p = 1.3, mean = 0.3."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Bernoulli distribution with p = 0.3, mode = 0.3."
    ) == ["invalid_configuration"]
    # Bare Bernoulli(p), missing p and conditional
    # sentences are not parsed.
    assert _kinds("Bernoulli(0.3): variance = 0.3.") == []
    assert _kinds(
        "Bernoulli distribution, variance = 0.3.") == []
    assert _kinds(
        "Bernoulli distribution with p = 0.3 given "
        "that it rained, variance = 0.3.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = bernoulli(traces)
    assert report["verdict"] == "errors_found"
    assert report["bernoulli_claims_checked"] == 9
    assert report["bernoulli_claims_correct"] == 8
    assert report["bernoulli_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert bernoulli(traces, tag="stats")[
        "total_traces"] == 1
    empty = bernoulli([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_bernoulli_claims"
    assert empty["bernoulli_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/bernoulli").json()
        assert "bernoulli_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]


def test_point_mass_outside_support_and_approx():
    # Only 0 and 1 carry mass.
    assert _kinds(
        "Bernoulli distribution with p = 0.3, "
        "P(X = 2) = 0, P(X >= 1) = 30%."
    ) == [None, None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Bernoulli distribution with p = 0.3, "
        "variance is about 0.22."
    ) == [None]
