"""Negative-binomial audit: r successes."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.negative_binomial import (
    extract_negative_binomial, negative_binomial)

# r = 3, p = 0.5, trials until 3rd success: mean r/p = 6,
# variance r q/p^2 = 6, sd 2.449, median 5, modes 4 and 5
# (tied), P(X = 5) = C(4,2) p^3 q^2 = 0.1875, P(X > 5) =
# 0.5. Claimed mean 3 is failures mean r q/p.
EVIDENCE = ("Negative binomial with r = 3, p = 0.5, "
            "so the mean is 3.")
WRONG = EVIDENCE
RIGHT = ("Negative binomial with r = 3, p = 0.5: "
         "P(X = 5) = 0.1875, P(X > 5) = 0.5, mean = 6, "
         "variance = 6, standard deviation = 2.449, "
         "median = 5, mode = 5.")
REQUEST = "What is the negative binomial mean?"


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
            for f in extract_negative_binomial(text)]


def test_grounded_failures_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_negative_binomial(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "r / p" in found[0]["detail"]
    assert "failures" in found[0]["detail"]


def test_correct_all_seven_and_traps():
    assert _kinds(RIGHT) == [None] * 7
    # Combinatorial factor dropped, variance p dropped,
    # sd = variance, median = mean, failures mode.
    found = extract_negative_binomial(
        "Negative binomial with r = 3, p = 0.5, "
        "P(X = 5) = 0.03125, variance = 3, "
        "standard deviation = 6, median = 6, mode = 1.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_variance",
        "wrong_standard_deviation", "wrong_median",
        "wrong_mode"]
    assert "combinatorial factor dropped" in found[0]["detail"]
    assert "p dropped" in found[1]["detail"]
    assert "square root" in found[2]["detail"]
    assert "mean quoted as the median" in found[3]["detail"]
    # Binomial variance trap + wrong tail.
    found = extract_negative_binomial(
        "Negative binomial with r = 3, p = 0.5, "
        "variance = 0.75, P(X > 5) = 0.5.")
    assert found[0]["kind"] is None  # P(X > 5) checked first
    assert found[1]["kind"] == "wrong_variance"
    assert "binomial variance" in found[1]["detail"]


def test_failures_convention_and_variants():
    assert _kinds(
        "Negative binomial failures before the 3rd "
        "success with r = 3, p = 0.5: P(X = 2) = "
        "0.1875, mean = 3, median = 2, mode = 2."
    ) == [None] * 4
    # r from words, percent p/probability.
    assert _kinds(
        "Negative binomial until 3 successes with "
        "success probability 50%, P(X = 5) = 18.75%."
    ) == [None]
    # Support: 3rd success cannot land before trial 3.
    assert _kinds(
        "Negative binomial with r = 3, p = 0.5, "
        "P(X = 2) = 0.") == [None]
    # r = 1 reduces to geometric trials mean 1/p.
    assert _kinds(
        "Negative binomial with r = 1, p = 0.25, "
        "mean = 4.") == [None]


def test_invalid_and_unrelated():
    assert _kinds(
        "Negative binomial with r = 3, p = 1.5, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Negative binomial with r = 0, p = 0.5, mean = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Negative binomial with r = 3, p = 0.5, "
        "P(X = 5) = 1.4.") == ["invalid_configuration"]
    assert _kinds(
        "Negative binomial with r = 3, p = 0.5, "
        "variance = -6.") == ["invalid_configuration"]
    assert _kinds("With r = 3, p = 0.5, mean = 3.") == []
    assert _kinds(
        "Negative binomial with r = 3, p = 0.5 given "
        "that it rained, mean = 3.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = negative_binomial(traces)
    assert report["verdict"] == "errors_found"
    assert report["negative_binomial_claims_checked"] == 8
    assert report["negative_binomial_claims_correct"] == 7
    assert report["negative_binomial_error_rate"] == 0.125
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert negative_binomial(traces, tag="stats")[
        "total_traces"] == 1
    empty = negative_binomial([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_negative_binomial_claims"
    assert empty["negative_binomial_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/negative-binomial").json()
        assert "negative_binomial_claims_checked" in body
        assert "wrong_mode" in body["by_kind"]
