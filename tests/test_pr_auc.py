"""PR AUC audit: AP is not ROC AUC."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.pr_auc import extract_pr_auc, pr_auc
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Positives [0.9, 0.8, 0.4] vs negatives [0.7, 0.3, 0.2]:
# ranks 1, 2, 4, precisions 1, 1, 0.75, AP 0.917,
# trapezoidal PR AUC 0.903, ROC AUC 0.889, prevalence 0.5.
BASE = ("Positive scores [0.9, 0.8, 0.4], "
        "negative scores [0.7, 0.3, 0.2], so ")
EVIDENCE = BASE + "average precision is 0.889."
WRONG = EVIDENCE
RIGHT = BASE + "average precision is 0.917."
REQUEST = "What average precision do these scores give?"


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
    return [f["kind"] for f in extract_pr_auc(text)]


def test_grounded_roc_auc_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_pr_auc(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_average_precision"]
    assert "0.916667" in found[0]["detail"]
    assert "ROC AUC" in found[0]["detail"]


def test_ap_pr_auc_and_baseline_values():
    assert _kinds(RIGHT) == [None]
    assert _kinds(
        BASE + "AP is 91.7% and the PR AUC is 0.903 "
        "and the prevalence baseline is 0.5.") == [
        None, None, None]
    # AP quoted as trapezoidal PR AUC.
    found = extract_pr_auc(BASE + "the PR AUC is 0.917.")
    assert found[0]["kind"] == "wrong_pr_auc"
    assert "average precision" in found[0]["detail"]
    # Prevalence quoted as AP.
    found = extract_pr_auc(
        BASE + "average precision is 0.5.")
    assert found[0]["kind"] == "wrong_average_precision"
    assert "prevalence" in found[0]["detail"]


def test_baseline_trap_and_ties():
    # Imbalanced: baseline is prevalence 0.25, not 0.5.
    found = extract_pr_auc(
        "Positive scores [0.9], "
        "negative scores [0.8, 0.7, 0.6], so the "
        "random baseline is 0.5.")
    assert found[0]["kind"] == "wrong_baseline"
    assert "0.25" in found[0]["detail"]
    assert _kinds(
        "Positive scores [0.9], "
        "negative scores [0.8, 0.7, 0.6], so the "
        "prevalence is 0.25.") == [None]
    # Tied scores move together: one threshold, precision
    # 2/3 at full recall, AP 0.667.
    assert _kinds(
        "Positive scores [0.5, 0.5], "
        "negative scores [0.5], so average precision "
        "is 0.667.") == [None]
    # Perfect ranking is AP 1 however many negatives.
    assert _kinds(
        "Positive scores [0.9, 0.8], "
        "negative scores [0.7, 0.6, 0.5], so average "
        "precision is 1.") == [None]


def test_invalid_configurations():
    found = extract_pr_auc(
        BASE + "average precision is 1.2.")
    assert found[0]["kind"] == "invalid_configuration"
    found = extract_pr_auc(
        "Positive scores [], negative scores [0.2], "
        "so average precision is 0.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "undefined" in found[0]["detail"]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "Positive class scores are [0.9, 0.8], "
        "negative class scores are [0.1, 0.2]; "
        "AUC-PR is 1.") == [None]
    # MAP averages over queries: not audited as AP.
    assert _kinds(
        BASE + "mean average precision is 0.5.") == []
    # No scores: nothing to recompute.
    assert _kinds("Average precision is 0.85 here.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["clf"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = pr_auc(traces)
    assert report["verdict"] == "errors_found"
    assert report["pr_auc_claims_checked"] == 2
    assert report["pr_auc_claims_correct"] == 1
    assert report["pr_auc_error_rate"] == 0.5
    assert report["by_kind"]["wrong_average_precision"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert pr_auc(traces, tag="clf")["total_traces"] == 1
    empty = pr_auc([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_pr_auc_claims"
    assert empty["pr_auc_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/pr-auc").json()
        assert "pr_auc_claims_checked" in body
        assert "wrong_average_precision" in body["by_kind"]
