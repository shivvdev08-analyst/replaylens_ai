"""MCC audit: accuracy is not MCC."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.mcc import extract_mcc, mcc
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# TP 40, TN 45, FP 10, FN 5: accuracy 0.85, F1 0.842,
# balanced accuracy 0.854, MCC 0.704.
BASE = "TP = 40, TN = 45, FP = 10, FN = 5, so "
EVIDENCE = BASE + "the MCC is 0.85."
WRONG = EVIDENCE
RIGHT = BASE + "the MCC is 0.704."
REQUEST = "What MCC do TP, TN, FP and FN give?"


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
    return [f["kind"] for f in extract_mcc(text)]



def test_grounded_accuracy_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_mcc(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mcc"]
    assert "0.703526" in found[0]["detail"]
    assert "accuracy" in found[0]["detail"]


def test_mcc_and_balanced_values():
    assert _kinds(RIGHT) == [None]
    assert _kinds(
        BASE + "balanced accuracy is 0.854 and "
        "the MCC is 70.4%.") == [None, None]
    assert _kinds(
        BASE + "balanced accuracy is 0.889.") == [
            "wrong_balanced_accuracy"]
    found = extract_mcc(
        BASE + "balanced accuracy is 0.889.")
    assert "recall alone" in found[0]["detail"]


def test_mcc_traps():
    # F1 quoted as MCC (true negatives ignored).
    found = extract_mcc(BASE + "the MCC is 0.842.")
    assert found[0]["kind"] == "wrong_mcc"
    assert "F1" in found[0]["detail"]
    # Balanced accuracy quoted as MCC.
    found = extract_mcc(BASE + "the MCC is 0.854.")
    assert "balanced accuracy" in found[0]["detail"]
    # Worse than chance: MCC is negative, a real value.
    assert _kinds(
        "TP = 10, TN = 10, FP = 40, FN = 40, so "
        "the MCC is -0.6.") == [None]


def test_invalid_and_undefined():
    found = extract_mcc(
        "TP = -5, TN = 45, FP = 10, FN = 5, so "
        "the MCC is 0.7.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "cannot be negative" in found[0]["detail"]
    # No predicted positives: MCC undefined, not 1;
    # 0 accepted by convention.
    found = extract_mcc(
        "TP = 0, TN = 90, FP = 0, FN = 10, so "
        "the MCC is 1.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "undefined" in found[0]["detail"]
    assert _kinds(
        "TP = 0, TN = 90, FP = 0, FN = 10, so "
        "the MCC is 0.") == [None]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "40 true positives, 45 true negatives, "
        "10 false positives, 5 false negatives; "
        "Matthews correlation coefficient is 0.704."
    ) == [None]
    # No counts: nothing to recompute.
    assert _kinds("The MCC is 0.85 here.") == []
    assert _kinds("Hello, the answer is 42.") == []
    # Counts without an MCC context are not audited.
    assert _kinds(
        "TP = 40, TN = 45, FP = 10, FN = 5.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["clf"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = mcc(traces)
    assert report["verdict"] == "errors_found"
    assert report["mcc_claims_checked"] == 2
    assert report["mcc_claims_correct"] == 1
    assert report["mcc_error_rate"] == 0.5
    assert report["by_kind"]["wrong_mcc"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert mcc(traces, tag="clf")["total_traces"] == 1
    empty = mcc([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_mcc_claims"
    assert empty["mcc_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/mcc").json()
        assert "mcc_claims_checked" in body
        assert "wrong_mcc" in body["by_kind"]
