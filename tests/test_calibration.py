"""Calibration audit: Brier is a mean, ECE is binned."""
from fastapi.testclient import TestClient

from app import __version__
from app.calibration import calibration, extract_calibration
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Probabilities [0.85, 0.82, 0.15, 0.12, 0.18] vs labels
# [1, 0, 0, 0, 0]: SSE 0.764, Brier 0.153, log loss
# 0.473 nats (0.683 bits), ECE 0.224 (10 bins), MAE 0.284,
# worst bin 0.335, unweighted bin average 0.243.
BASE = ("Predicted probabilities "
        "[0.85, 0.82, 0.15, 0.12, 0.18], "
        "labels [1, 0, 0, 0, 0], so ")
EVIDENCE = BASE + "the Brier score is 0.764."
WRONG = EVIDENCE
RIGHT = BASE + "the Brier score is 0.153."
REQUEST = "What Brier score do these probabilities give?"


def _trace(steps, agent="judge-agent", tags=()):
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
    return [f["kind"] for f in extract_calibration(text)]


def test_grounded_sse_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_calibration(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_brier_score"]
    assert "0.15284" in found[0]["detail"]
    assert "sum of squared errors" in found[0]["detail"]


def test_brier_log_loss_and_ece_values():
    assert _kinds(RIGHT) == [None]
    assert _kinds(
        BASE + "the log loss is 0.473 and the ECE is "
        "0.224.") == [None, None]
    assert _kinds(
        BASE + "expected calibration error (ECE) is "
        "22.4%.") == [None]
    # Bits quoted as nats.
    found = extract_calibration(
        BASE + "the log loss is 0.683.")
    assert found[0]["kind"] == "wrong_log_loss"
    assert "bits" in found[0]["detail"]
    # MAE quoted as ECE.
    found = extract_calibration(BASE + "the ECE is 0.284.")
    assert found[0]["kind"] == "wrong_ece"
    assert "mean absolute error" in found[0]["detail"]
    # Worst bin quoted as ECE.
    found = extract_calibration(BASE + "the ECE is 0.335.")
    assert "maximum calibration error" in found[0]["detail"]


def test_bins_and_certain_predictions():
    # One bin: |accuracy 0.2 - mean confidence 0.424| = 0.224
    # here by coincidence of the numbers; two bins group
    # [0.85, 0.82] and the rest, same as ten for this data.
    assert _kinds(
        BASE + "the ECE with 2 bins is 0.224.") == [None]
    # Perfect certain predictions: all three are 0.
    assert _kinds(
        "Predicted probabilities [1, 0], labels [1, 0], "
        "so the Brier score is 0 and the log loss is 0 "
        "and the ECE is 0.") == [None, None, None]
    # Confidently wrong: log loss is infinite, not finite.
    found = extract_calibration(
        "Predicted probabilities [1, 0.5], labels [0, 1], "
        "so the log loss is 10.")
    assert found[0]["kind"] == "wrong_log_loss"
    assert "infinite" in found[0]["detail"]


def test_invalid_configurations():
    found = extract_calibration(
        BASE + "the Brier score is 1.2.")
    assert found[0]["kind"] == "invalid_configuration"
    found = extract_calibration(
        "Predicted probabilities [1.5, 0.2], "
        "labels [1, 0], so the Brier score is 0.1.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "outside [0, 1]" in found[0]["detail"]
    found = extract_calibration(
        "Predicted probabilities [0.5, 0.2], "
        "labels [1], so the log loss is 0.7.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "one label per" in found[0]["detail"]
    found = extract_calibration(
        "Predicted probabilities [], labels [], "
        "so the ECE is 0.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "undefined" in found[0]["detail"]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "Probabilities are [0.9, 0.1], outcomes are "
        "[1, 0]; logarithmic loss is 0.105.") == [None]
    # No lists: nothing to recompute.
    assert _kinds("The Brier score is 0.1 here.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["clf"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = calibration(traces)
    assert report["verdict"] == "errors_found"
    assert report["calibration_claims_checked"] == 2
    assert report["calibration_claims_correct"] == 1
    assert report["calibration_error_rate"] == 0.5
    assert report["by_kind"]["wrong_brier_score"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert calibration(traces, tag="clf")["total_traces"] == 1
    empty = calibration([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_calibration_claims"
    assert empty["calibration_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/calibration").json()
        assert "calibration_claims_checked" in body
        assert "wrong_brier_score" in body["by_kind"]
