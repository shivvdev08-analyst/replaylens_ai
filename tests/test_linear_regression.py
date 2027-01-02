"""Linear regression audit: slope is
Sxy/Sxx, not r."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.linear_regression import (
    extract_linear_regression, linear_regression)
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# x 1..5, y 2/4/5/4/5: x-bar 3, y-bar 4, Sxy 6,
# Sxx 10, Syy 6, slope 0.6, intercept 2.2, r 0.775,
# R-squared 0.6, prediction at x=6 is 5.8. Claimed
# slope 0.77 is r.
EVIDENCE = ("Regression: x values 1, 2, 3, 4 and 5, "
            "y values 2, 4, 5, 4 and 5, so the slope "
            "is 0.77.")
WRONG = EVIDENCE
RIGHT = ("x values 1, 2, 3, 4 and 5, y values 2, 4, "
         "5, 4 and 5, slope = 0.6, intercept = 2.2, "
         "r = 0.775, R-squared = 0.6, predicted y "
         "at x = 6 is 5.8.")
REQUEST = "What is the regression result?"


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
            for f in extract_linear_regression(text)]


def test_grounded_r_as_slope_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_linear_regression(WRONG)
    assert [f["kind"] for f in found] == ["wrong_slope"]
    assert "slope is 0.6" in found[0]["detail"]
    assert "correlation" in found[0]["detail"]


def test_correct_slope_intercept_r_r2_prediction():
    assert _kinds(RIGHT) == [None] * 5
    # Intercept as y-bar, R-squared as r, prediction
    # without intercept: all named traps.
    found = extract_linear_regression(
        "x = [1, 2, 3, 4, 5], y = [2, 4, 5, 4, 5], "
        "intercept = 4, R-squared = 0.775, predicted "
        "y at x = 6 is 3.6.")
    assert [f["kind"] for f in found] == [
        "wrong_intercept", "wrong_r_squared",
        "wrong_prediction"]
    assert "passes through" in found[0]["detail"]
    assert "r quoted as R-squared" in found[1]["detail"]
    assert "intercept dropped" in found[2]["detail"]
    # Inverse regression slope Sxy/Syy = 1.0 named.
    found = extract_linear_regression(
        "x values 1, 2, 3, 4 and 5, y values 2, 4, "
        "5, 4 and 5, slope = 1.0.")
    assert found[0]["kind"] == "wrong_slope"
    assert "inverse regression" in found[0]["detail"]


def test_negative_relationship():
    # x 1..4, y 8/6/4/2: perfect line slope -2,
    # intercept 10, r -1, R-squared 1.
    assert _kinds(
        "x values 1, 2, 3 and 4, y values 8, 6, 4 "
        "and 2, slope = -2, intercept = 10, "
        "r = -1, R-squared = 100%, predicted y at "
        "x = 5 is 0.") == [None] * 5


def test_invalid_configurations():
    assert _kinds(
        "x values 1, 2, 3, y values 2, 4, "
        "slope = 1.") == ["invalid_configuration"]
    assert _kinds(
        "x values 2, 2, 2, y values 1, 2, 3, "
        "slope = 0.") == ["invalid_configuration"]
    assert _kinds(
        "x values 1, 2, 3, 4 and 5, y values 2, 4, "
        "5, 4 and 5, r = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "x values 1, 2, 3, 4 and 5, y values 2, 4, "
        "5, 4 and 5, R-squared = 1.5."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    assert _kinds("The slope is steep.") == []
    # Multiple regression is a different model: skipped.
    assert _kinds(
        "Multiple regression: x values 1, 2, 3, "
        "y values 2, 4, 5, slope = 9.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = linear_regression(traces)
    assert report["verdict"] == "errors_found"
    assert report["linear_regression_claims_checked"] == 6
    assert report["linear_regression_claims_correct"] == 5
    assert report["linear_regression_error_rate"] == 0.167
    assert report["by_kind"]["wrong_slope"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert linear_regression(traces, tag="stats")[
        "total_traces"] == 1
    empty = linear_regression([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_linear_regression_claims"
    assert empty["linear_regression_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get(
            "/metrics/linear-regression").json()
        assert "linear_regression_claims_checked" in body
        assert "wrong_slope" in body["by_kind"]
