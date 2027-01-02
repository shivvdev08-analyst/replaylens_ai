"""Hypergeometric audit: without replacement."""
from fastapi.testclient import TestClient

from app import __version__
from app.hypergeometric import (
    extract_hypergeometric, hypergeometric)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# N = 20, K = 5, n = 4: mean nK/N = 1, variance
# n p (1-p) (N-n)/(N-1) = 0.632, sd 0.795, median 1,
# mode 1, P(X = 1) = C(5,1)C(15,3)/C(20,4) = 0.4696,
# P(X >= 1) = 0.7183. Claimed variance 0.75 is the
# binomial variance n p (1-p).
EVIDENCE = ("Hypergeometric with N = 20, K = 5, n = 4, "
            "so the variance is 0.75.")
WRONG = EVIDENCE
RIGHT = ("Hypergeometric with N = 20, K = 5, n = 4: "
         "P(X = 1) = 0.4696, P(X >= 1) = 0.7183, "
         "mean = 1, variance = 0.632, "
         "standard deviation = 0.795, median = 1, "
         "mode = 1.")
REQUEST = "What is the hypergeometric variance?"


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
            for f in extract_hypergeometric(text)]


def test_grounded_binomial_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_hypergeometric(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "binomial variance" in found[0]["detail"]
    assert "finite population correction" in found[0]["detail"]


def test_correct_all_seven_and_traps():
    assert _kinds(RIGHT) == [None] * 7
    # Binomial probability, K as mean, sd = variance,
    # wrong tail.
    found = extract_hypergeometric(
        "Hypergeometric with N = 20, K = 5, n = 4, "
        "P(X = 1) = 0.4219, mean = 5, "
        "standard deviation = 0.632.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_mean",
        "wrong_standard_deviation"]
    assert "binomial probability" in found[0]["detail"]
    assert "whole population" in found[1]["detail"]
    assert "square root" in found[2]["detail"]
    found = extract_hypergeometric(
        "Hypergeometric with N = 20, K = 5, n = 4, "
        "P(X >= 1) = 0.2817, median = 2, mode = 0.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_median", "wrong_mode"]
    assert "wrong tail" in found[0]["detail"]


def test_variants_and_support():
    # Words for parameters, percent probability.
    assert _kinds(
        "Hypergeometric, population of 20, 5 successes "
        "in the population, 4 draws, P(X = 1) = 46.96%."
    ) == [None]
    # Support: at most min(n, K) successes.
    assert _kinds(
        "Hypergeometric with N = 20, K = 5, n = 4, "
        "P(X = 5) = 0.") == [None]
    # Drawing the whole population: variance 0.
    assert _kinds(
        "Hypergeometric with N = 20, K = 5, n = 20, "
        "mean = 5, variance = 0.") == [None, None]


def test_invalid_and_unrelated():
    assert _kinds(
        "Hypergeometric with N = 20, K = 25, n = 4, "
        "mean = 5.") == ["invalid_configuration"]
    assert _kinds(
        "Hypergeometric with N = 20, K = 5, n = 24, "
        "mean = 5.") == ["invalid_configuration"]
    assert _kinds(
        "Hypergeometric with N = 20, K = 5, n = 4, "
        "P(X = 1) = 1.4.") == ["invalid_configuration"]
    assert _kinds(
        "Hypergeometric with N = 20, K = 5, n = 4, "
        "variance = -0.632.") == ["invalid_configuration"]
    assert _kinds(
        "With N = 20, K = 5, n = 4, variance = 0.75.") == []
    assert _kinds(
        "Hypergeometric with N = 20, K = 5, n = 4 given "
        "that it rained, variance = 0.75.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = hypergeometric(traces)
    assert report["verdict"] == "errors_found"
    assert report["hypergeometric_claims_checked"] == 8
    assert report["hypergeometric_claims_correct"] == 7
    assert report["hypergeometric_error_rate"] == 0.125
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert hypergeometric(traces, tag="stats")[
        "total_traces"] == 1
    empty = hypergeometric([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_hypergeometric_claims"
    assert empty["hypergeometric_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/hypergeometric").json()
        assert "hypergeometric_claims_checked" in body
        assert "wrong_mode" in body["by_kind"]
