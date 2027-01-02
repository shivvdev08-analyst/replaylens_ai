"""Classification audit: grounded, wrong metric."""
from fastapi.testclient import TestClient

from app import __version__
from app.classification import classification, extract_classification
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The classifier results table lists TP = 80, FP = 20, "
            "FN = 40, TN = 860 and precision 0.67.")
WRONG = ("With TP = 80, FP = 20, FN = 40 and TN = 860, "
         "the precision is 0.67.")
RIGHT = WRONG.replace("is 0.67", "is 0.8")
REQUEST = "What is the precision of the classifier?"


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
    return [f["kind"] for f in extract_classification(text)]


def test_precision_recall_swap_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding
    # passes; only the formula sees precision = 80/100 = 0.8
    # and 0.67 is the recall, 80/120.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_classification(WRONG)
    assert [f["kind"] for f in found] == ["wrong_precision"]
    assert "is 0.8 (80%), not 0.67" in found[0]["detail"]


def test_metric_forms():
    assert _kinds(RIGHT) == [None]
    # Recall 80/120 = 0.667, accuracy 940/1000, specificity
    # 860/880 = 0.977 -- percent and decimal both read.
    assert _kinds(
        "With TP = 80, FP = 20, FN = 40 and TN = 860, recall "
        "is 0.67, accuracy is 94% and specificity is 0.977."
    ) == [None, None, None]
    assert _kinds(
        "With TP = 80, FP = 20, FN = 40 and TN = 860, recall "
        "is 0.8.") == ["wrong_recall"]
    assert _kinds(
        "With TP = 80, FP = 20, FN = 40 and TN = 860, "
        "accuracy is 0.8.") == ["wrong_accuracy"]
    assert _kinds(
        "With FP = 20 and TN = 860, specificity is 0.86."
    ) == ["wrong_specificity"]
    # Sensitivity is recall under another name.
    assert _kinds(
        "With TP = 90 and FN = 10, sensitivity is 0.9.") == [None]
    # Counts in words: "80 true positives".
    assert _kinds(
        "80 true positives, 20 false positives and 40 false "
        "negatives give a recall of 0.67.") == [None]


def test_f1_harmonic_mean():
    # From counts: 160/(160+20+40) = 0.727.
    assert _kinds(
        "With TP = 80, FP = 20 and FN = 40, the F1 score "
        "is 0.73.") == [None]
    assert _kinds(
        "With TP = 80, FP = 20 and FN = 40, the F1 score "
        "is 0.8.") == ["wrong_f1"]
    # From precision + recall: harmonic 2*.8*.6/1.4 = 0.686,
    # not the plain average 0.70.
    assert _kinds(
        "With precision 0.8 and recall 0.6, the F1 score "
        "is 0.69.") == [None]
    assert _kinds(
        "With precision 0.8 and recall 0.6, the F1 score "
        "is 0.70.") == ["wrong_f1"]


def test_undefined_and_impossible():
    # No predicted positives: precision is undefined, not 1.
    assert _kinds(
        "With TP = 0 and FP = 0, the precision is 1."
    ) == ["undefined_metric"]
    # No actual positives: recall undefined.
    assert _kinds(
        "With TP = 0 and FN = 0, the recall is 0."
    ) == ["undefined_metric"]
    assert _kinds(
        "With TP = 80 and FP = 20, the precision is 120%."
    ) == ["impossible_metric"]
    assert _kinds(
        "With TP = -80 and FP = 20, the precision is 0.8."
    ) == ["impossible_metric"]


def test_rounding_and_bare_claim():
    # About = 5% tolerance.
    assert _kinds(RIGHT.replace("is 0.8", "is about 0.82")) == [None]
    assert _kinds(RIGHT.replace("is 0.8", "is about 0.6")
                  ) == ["wrong_precision"]
    # No counts stated: not a checkable claim.
    assert extract_classification("The precision is 0.9.") == []
    # Precision alone cannot check F1.
    assert extract_classification(
        "With precision 0.8, the F1 score is 0.7.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")], agent="quiet-agent"),
    ]
    result = classification(traces)
    assert result["verdict"] == "errors_found"
    assert result["classification_claims_checked"] == 2
    assert result["classification_claims_correct"] == 1
    assert result["classification_error_rate"] == 0.5
    assert result["by_kind"]["wrong_precision"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert classification(traces, agent_name="good")["verdict"] == "clean"
    assert classification(traces, tag="eval")["total_traces"] == 1
    quiet = classification([traces[2]])
    assert quiet["verdict"] == "no_classification_claims"
    assert quiet["classification_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "classification-demo", "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"]["passed"] is True
    result = client.get("/metrics/classification").json()
    assert result["by_kind"]["wrong_precision"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
