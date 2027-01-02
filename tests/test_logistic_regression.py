"""Logistic regression audit: odds are
not probability."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.logistic_regression import (
    extract_logistic_regression, logistic_regression)
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# intercept -1, coefficient 0.5, x = 4: z = 1,
# p = sigmoid(1) = 0.731, odds = e = 2.718,
# odds ratio = exp(0.5) = 1.649. Claimed probability
# 2.72 is the odds.
EVIDENCE = ("Logistic regression: intercept -1, "
            "coefficient 0.5, x = 4, so the "
            "probability is 2.72.")
WRONG = EVIDENCE
RIGHT = ("intercept -1, coefficient 0.5, x = 4, "
         "log-odds = 1, odds = 2.718, odds ratio "
         "= 1.649, probability = 73.1%.")
REQUEST = "What is the logistic regression result?"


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
            for f in extract_logistic_regression(text)]


def test_grounded_odds_as_probability_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_logistic_regression(WRONG)
    assert [f["kind"] for f in found] == [
        "invalid_configuration"]
    assert "0.731059" in found[0]["detail"]
    assert "odds" in found[0]["detail"]


def test_correct_all_four_scales():
    assert _kinds(RIGHT) == [None] * 4
    # Beta as odds ratio, probability as odds,
    # sigmoid(-z) as probability: named traps.
    found = extract_logistic_regression(
        "intercept -1, coefficient 0.5, x = 4, "
        "odds ratio = 0.5, odds = 0.731, "
        "probability = 0.269.")
    assert [f["kind"] for f in found] == [
        "wrong_odds_ratio", "wrong_odds",
        "wrong_probability"]
    assert "log-odds" in found[0]["detail"]
    assert "probability quoted as odds" in found[1]["detail"]
    assert "sign flip" in found[2]["detail"]
    # 1 + beta as odds ratio named; odds ratio needs
    # only the coefficient.
    found = extract_logistic_regression(
        "The coefficient is 0.5, so the odds ratio "
        "is 1.5.")
    assert found[0]["kind"] == "wrong_odds_ratio"
    assert "1 + beta" in found[0]["detail"]


def test_negative_coefficient():
    # intercept 2, coefficient -1, x = 2: z = 0,
    # p = 0.5, odds = 1, odds ratio = exp(-1) = 0.368.
    assert _kinds(
        "intercept 2, coefficient -1, x = 2, "
        "log-odds = 0, odds = 1, odds ratio = 0.368, "
        "probability = 0.5.") == [None] * 4


def test_invalid_configurations():
    assert _kinds(
        "intercept -1, coefficient 0.5, x = 4, "
        "odds = -2.") == ["invalid_configuration"]
    assert _kinds(
        "coefficient 0.5, odds ratio = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "intercept -1, coefficient 0.5, x = 4, "
        "probability = 120%."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    assert _kinds("The odds are in our favour.") == []
    # Probit is a different link: skipped.
    assert _kinds(
        "Probit: intercept -1, coefficient 0.5, "
        "x = 4, probability = 0.9.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = logistic_regression(traces)
    assert report["verdict"] == "errors_found"
    assert report["logistic_regression_claims_checked"] == 5
    assert report["logistic_regression_claims_correct"] == 4
    assert report["logistic_regression_error_rate"] == 0.2
    assert report["by_kind"]["invalid_configuration"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert logistic_regression(traces, tag="stats")[
        "total_traces"] == 1
    empty = logistic_regression([_trace([_out("Hello.")])])
    assert empty["verdict"] == (
        "no_logistic_regression_claims")
    assert empty["logistic_regression_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get(
            "/metrics/logistic-regression").json()
        assert "logistic_regression_claims_checked" in body
        assert "wrong_odds_ratio" in body["by_kind"]
