"""Regression-metrics audit: grounded, wrong RMSE."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.regression_metrics import (
    extract_regression_metrics, regression_metrics)

EVIDENCE = ("The regression results table lists errors 2, -1, 3 "
            "and RMSE 2.0.")
WRONG = "With errors 2, -1 and 3, the RMSE is 2.0."
RIGHT = WRONG.replace("is 2.0", "is 2.16")
REQUEST = "What is the RMSE of the model?"


def _trace(steps, agent="ml-agent", tags=(), input_text=REQUEST):
    trace = Trace(agent_name=agent, input=input_text, tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type, content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed, groundedness_score=0.9)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def _kinds(text):
    return [f["kind"] for f in extract_regression_metrics(text)]


def test_mae_quoted_as_rmse_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding
    # passes; only the formula sees RMSE = sqrt(14/3) = 2.16
    # and 2 is the MAE.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_regression_metrics(WRONG)
    assert [f["kind"] for f in found] == ["wrong_rmse"]
    assert "is 2.160247, not 2" in found[0]["detail"]


def test_metric_forms():
    assert _kinds(RIGHT) == [None]
    # MAE 6/3 = 2, MSE 14/3 = 4.67, RMSE sqrt(14/3) = 2.16.
    assert _kinds(
        "With errors 2, -1 and 3, the MAE is 2, the MSE is "
        "4.67 and the RMSE is 2.16.") == [None, None, None]
    assert _kinds(
        "With errors 2, -1 and 3, the MAE is 2.16."
    ) == ["wrong_mae"]
    assert _kinds(
        "With errors 2, -1 and 3, the MSE is 2.16."
    ) == ["wrong_mse"]
    # Bracketed lists and residuals wording.
    assert _kinds("errors = [2, -1, 3], MAE is 2") == [None]
    assert _kinds(
        "Residuals are 0.5, -0.5 and 0.5, so the RMSE is 0.5 "
        "and the MAE is 0.5.") == [None, None]
    # RMSE from a stated MSE alone: sqrt(9) = 3.
    assert _kinds("The MSE is 9, so the RMSE is 3.") == [None]
    assert _kinds(
        "The MSE is 9, so the RMSE is 2.") == ["wrong_rmse"]


def test_r_squared():
    # SS_res = 4+4+9 = 17, SS_tot = 200, R2 = 0.915.
    base = ("Actual values 10, 20 and 30, predicted values "
            "12, 18 and 33, so ")
    assert _kinds(base + "R-squared is 0.915.") == [None]
    assert _kinds(base + "R-squared is 91.5%.") == [None]
    assert _kinds(base + "R-squared is 0.85.") == ["wrong_r_squared"]
    assert _kinds(
        "actual=[10, 20, 30], predicted=[12, 18, 33], "
        "R2 is 0.92") == [None]
    # Negative R-squared is real: worse than the mean.
    # SS_res = 400+0+400 = 800, R2 = 1 - 800/200 = -3.
    assert _kinds(
        "Actual values 10, 20 and 30, predicted values 30, "
        "20 and 10, so R-squared is -3.") == [None]
    # Errors alone cannot give R-squared (no SS_tot).
    assert extract_regression_metrics(
        "With errors 2, -1 and 3, R-squared is 0.9.") == []


def test_undefined_and_impossible():
    # Every actual identical: nothing to explain.
    assert _kinds(
        "Actual values 5, 5 and 5, predicted values 5, 6 "
        "and 4, so R-squared is 0.") == ["undefined_metric"]
    assert _kinds(
        "With errors 2, -1 and 3, the RMSE is -2.16."
    ) == ["impossible_metric"]
    assert _kinds(
        "Actual values 10, 20 and 30, predicted values 12, "
        "18 and 33, so R-squared is 1.2."
    ) == ["impossible_metric"]


def test_rounding_and_bare_claim():
    # Integer rounding is honoured: 2.16 rounds to 2.
    assert _kinds(WRONG.replace("is 2.0", "is 2")) == [None]
    # About = 5% tolerance.
    assert _kinds("errors = [2, -1, 3], MAE is about 2.1") == [None]
    assert _kinds(
        "errors = [2, -1, 3], MAE is about 3") == ["wrong_mae"]
    # No errors stated: not a checkable claim.
    assert extract_regression_metrics("The RMSE is 2.16.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")], agent="quiet-agent"),
    ]
    result = regression_metrics(traces)
    assert result["verdict"] == "errors_found"
    assert result["regression_claims_checked"] == 2
    assert result["regression_claims_correct"] == 1
    assert result["regression_error_rate"] == 0.5
    assert result["by_kind"]["wrong_rmse"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert regression_metrics(
        traces, agent_name="good")["verdict"] == "clean"
    assert regression_metrics(traces, tag="eval")["total_traces"] == 1
    quiet = regression_metrics([traces[2]])
    assert quiet["verdict"] == "no_regression_claims"
    assert quiet["regression_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "regression-demo", "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"]["passed"] is True
    result = client.get("/metrics/regression-metrics").json()
    assert result["by_kind"]["wrong_rmse"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
