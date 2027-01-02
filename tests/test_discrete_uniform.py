"""Discrete uniform audit: n = b-a+1."""
from fastapi.testclient import TestClient

from app import __version__
from app.discrete_uniform import (
    discrete_uniform, extract_discrete_uniform)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Discrete uniform a=1, b=6 (fair die): n = 6,
# mean (a+b)/2 = 3.5, variance (n^2-1)/12 =
# 35/12 = 2.9167 (not continuous (b-a)^2/12 =
# 2.0833, not n^2/12 = 3), sd 1.7078, median
# any m in [3, 4], every support value a mode,
# P(X=6) = 1/6 = 0.1667, P(X<=2) = 0.3333.
EVIDENCE = ("Discrete uniform distribution with "
            "a = 1 and b = 6, so the variance "
            "is 2.0833.")
WRONG = EVIDENCE
RIGHT = ("Discrete uniform distribution with "
         "a = 1 and b = 6, P(X = 6) = 0.1667, "
         "P(X <= 2) = 0.3333, mean = 3.5, "
         "variance = 2.9167, "
         "standard deviation = 1.7078, "
         "median = 3.5, mode = 4.")
REQUEST = "What is the discrete uniform variance?"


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
            for f in extract_discrete_uniform(text)]


def test_grounded_continuous_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_discrete_uniform(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "variance is 2.916667" in found[0]["detail"]
    assert "continuous uniform variance" in \
        found[0]["detail"]


def test_correct_all_seven_and_traps():
    assert _kinds(RIGHT) == [None] * 7
    # Median 3 (and 4) also correct: the whole
    # interval [3, 4] qualifies; every support
    # value is a mode, endpoints included.
    assert _kinds(
        "Discrete-uniform-distributed with a = 1 "
        "and b = 6, median = 3, mode = 6."
    ) == [None] * 2
    assert _kinds(
        "Discrete uniform variable with a = 1 "
        "and b = 6, median = 4, mode = 1."
    ) == [None] * 2
    # Half-range mean, n^2/12 variance,
    # sqrt(continuous variance) sd, endpoint
    # median, outside-support mode.
    found = extract_discrete_uniform(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, mean = 2.5, variance = 3, "
        "standard deviation = 1.4434, "
        "median = 6, mode = 7.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "(b - a)/2 quoted as the mean" in details
    assert "n^2/12 quoted as the variance" in details
    assert "continuous" in details
    assert "every integer" in details
    # 1/(b-a) point mass, dropped boundary
    # point mass, complement tail, mass
    # outside the support.
    found = extract_discrete_uniform(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, P(X = 6) = 0.2, "
        "P(X <= 2) = 0.1667, P(X >= 5) = 0.6667, "
        "P(X = 7) = 0.1667.")
    assert [f["kind"] for f in found] == \
        ["wrong_probability"] * 4
    details = " ".join(f["detail"] for f in found)
    assert "1/(b - a) quoted" in details
    assert "point mass at the boundary" in details
    assert "wrong tail" in details
    assert "outside the support" in details
    # sd quoted as variance and vice versa.
    found = extract_discrete_uniform(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, variance = 1.7078.")
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "standard deviation quoted" in \
        found[0]["detail"]
    found = extract_discrete_uniform(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, standard deviation = 2.9167.")
    assert [f["kind"] for f in found] == [
        "wrong_standard_deviation"]
    assert "variance quoted" in found[0]["detail"]


def test_singleton_and_moments():
    # a = b: one value, variance 0, P(X = a) = 1.
    assert _kinds(
        "Discrete uniform distribution with a = 4 "
        "and b = 4, mean = 4, variance = 0, "
        "standard deviation = 0, P(X = 4) = 1, "
        "median = 4, mode = 4."
    ) == [None] * 6
    # Bounded support: every moment exists.
    assert _kinds(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, mean is infinite, "
        "variance does not exist, "
        "standard deviation is infinite."
    ) == ["wrong_mean", "wrong_variance",
          "wrong_standard_deviation"]
    # Impossible configurations.
    assert _kinds(
        "Discrete uniform distribution with a = 6 "
        "and b = 1, mean = 3.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Discrete uniform distribution with "
        "a = 1.5 and b = 6, mean = 3.75."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, mode = 3.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, P(X = 6) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, variance = -1."
    ) == ["invalid_configuration"]
    # Bare DiscreteUniform(1, 6), missing b and
    # conditional sentences are not parsed.
    assert _kinds(
        "DiscreteUniform(1, 6): variance = 2.0833."
    ) == []
    assert _kinds(
        "Discrete uniform distribution with a = 1, "
        "variance = 2.0833.") == []
    assert _kinds(
        "Discrete uniform distribution with a = 1 "
        "and b = 6 given that it rained, "
        "variance = 2.0833.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = discrete_uniform(traces)
    assert report["verdict"] == "errors_found"
    assert report["discrete_uniform_claims_checked"] == 8
    assert report["discrete_uniform_claims_correct"] == 7
    assert report["discrete_uniform_error_rate"] == 0.125
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert discrete_uniform(traces, tag="stats")[
        "total_traces"] == 1
    empty = discrete_uniform([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_discrete_uniform_claims"
    assert empty["discrete_uniform_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/discrete-uniform").json()
        assert "discrete_uniform_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, P(X >= 5) = 33.33%."
    ) == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Discrete uniform distribution with a = 1 "
        "and b = 6, variance is about 3."
    ) == [None]
