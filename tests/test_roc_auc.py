"""ROC AUC audit: Gini is not the AUC."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.roc_auc import extract_roc_auc, roc_auc
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Positives [0.9, 0.8, 0.4] vs negatives [0.7, 0.3, 0.2]:
# 8 of 9 pairs rank correctly, AUC 0.889, Gini 0.778.
BASE = ("Positive scores [0.9, 0.8, 0.4], "
        "negative scores [0.7, 0.3, 0.2], so ")
EVIDENCE = BASE + "the ROC AUC is 0.778."
WRONG = EVIDENCE
RIGHT = BASE + "the ROC AUC is 0.889."
REQUEST = "What ROC AUC do these scores give?"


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
    return [f["kind"] for f in extract_roc_auc(text)]


def test_grounded_gini_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_roc_auc(WRONG)
    assert [f["kind"] for f in found] == ["wrong_auc"]
    assert "0.888889" in found[0]["detail"]
    assert "Gini" in found[0]["detail"]


def test_auc_and_gini_values():
    assert _kinds(RIGHT) == [None]
    assert _kinds(
        BASE + "the AUC is 88.9% and the Gini "
        "coefficient is 0.778.") == [None, None]
    # AUC itself quoted as Gini.
    found = extract_roc_auc(
        BASE + "the Gini coefficient is 0.889.")
    assert found[0]["kind"] == "wrong_gini"
    assert "AUC itself" in found[0]["detail"]
    # Ties count half: one tied pair is chance level.
    assert _kinds(
        "Positive scores [0.5], negative scores [0.5], "
        "so the AUC is 0.5.") == [None]


def test_auc_traps_and_roc_points():
    # Flipped labels: 1 - AUC quoted as AUC.
    found = extract_roc_auc(BASE + "the AUC is 0.111.")
    assert found[0]["kind"] == "wrong_auc"
    assert "flipped" in found[0]["detail"]
    # Trapezoidal area under stated ROC points.
    points = ("ROC points (0, 0), (0.1, 0.5), "
              "(0.3, 0.8), (1, 1) give ")
    assert _kinds(points + "an AUC of 0.785.") == [None]
    assert _kinds(points + "an AUC of 0.75.") == [
        "wrong_auc"]
    # Worse than chance is real, never impossible.
    assert _kinds(
        "Positive scores [0.2], negative scores [0.8], "
        "so the AUC is 0.") == [None]


def test_invalid_configurations():
    found = extract_roc_auc(BASE + "the AUC is 1.2.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "above 1" in found[0]["detail"]
    found = extract_roc_auc(
        "Positive scores [], negative scores [0.2], "
        "so the AUC is 0.9.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "empty positive" in found[0]["detail"]
    found = extract_roc_auc(
        "ROC points (0, 0), (0.3, 0.8), (0.1, 0.5), "
        "(1, 1) give an AUC of 0.8.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "must not decrease" in found[0]["detail"]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "Positive class scores are [0.9, 0.8], "
        "negative class scores are [0.1, 0.2]; "
        "AUC-ROC is 1.") == [None]
    # No scores or points: nothing to recompute.
    assert _kinds("The AUC is 0.85 here.") == []
    assert _kinds("Hello, the answer is 42.") == []
    # Scores without an AUC context are not audited.
    assert _kinds(
        "Positive scores [0.9], "
        "negative scores [0.1].") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["clf"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = roc_auc(traces)
    assert report["verdict"] == "errors_found"
    assert report["roc_auc_claims_checked"] == 2
    assert report["roc_auc_claims_correct"] == 1
    assert report["roc_auc_error_rate"] == 0.5
    assert report["by_kind"]["wrong_auc"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert roc_auc(traces, tag="clf")["total_traces"] == 1
    empty = roc_auc([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_roc_auc_claims"
    assert empty["roc_auc_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/roc-auc").json()
        assert "roc_auc_claims_checked" in body
        assert "wrong_auc" in body["by_kind"]
