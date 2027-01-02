"""Cross-validation audit: grounded, swapped sizes."""
from fastapi.testclient import TestClient

from app import __version__
from app.cross_validation import (
    cross_validation, extract_cross_validation)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# 5-fold on 1,000 rows: folds of 200, training sets of 800.
BASE = "With 5-fold cross-validation on 1,000 rows, "
EVIDENCE = BASE + "each model trains on 200 rows."
WRONG = EVIDENCE
RIGHT = BASE + "each model trains on 800 rows."
REQUEST = "How big is each training set in cross-validation?"


def _trace(steps, agent="ml-agent", tags=()):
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
    return [f["kind"] for f in extract_cross_validation(text)]


def test_grounded_swap_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_cross_validation(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_training_size"]
    assert "800" in found[0]["detail"]
    assert "validation fold size" in found[0]["detail"]


def test_fold_and_training_sizes():
    assert _kinds(RIGHT) == [None]
    assert _kinds(BASE + "each fold has 200 rows.") == [None]
    assert _kinds(BASE + "fold size is 200.") == [None]
    assert _kinds(
        BASE + "validation set is 200 rows.") == [None]
    assert _kinds(BASE + "training size is 800.") == [None]
    found = extract_cross_validation(
        BASE + "each fold has 800 rows.")
    assert found[0]["kind"] == "wrong_fold_size"
    assert "training size" in found[0]["detail"]
    # Shares: fold 1/5 = 20%, training 4/5 = 80%.
    assert _kinds(BASE + "each fold is 20% of the data.") \
        == [None]
    assert _kinds(BASE + "training share is 80%.") == [None]
    found = extract_cross_validation(
        BASE + "each model trains on 20% of the data.")
    assert found[0]["kind"] == "wrong_training_size"
    assert "validation fold share" in found[0]["detail"]


def test_times_tested_and_trained():
    assert _kinds(
        "In 5-fold cross-validation, each sample is "
        "tested once.") == [None]
    found = extract_cross_validation(
        "In 5-fold cross-validation, each sample is "
        "tested 5 times.")
    assert found[0]["kind"] == "wrong_times_tested"
    assert "exactly one validation fold" in found[0]["detail"]
    assert _kinds(
        "In 5-fold cross-validation, each sample is in "
        "training 4 times.") == [None]
    found = extract_cross_validation(
        "In 5-fold cross-validation, each sample is in "
        "training 5 times.")
    assert found[0]["kind"] == "wrong_times_trained"
    assert "held out" in found[0]["detail"]
    found = extract_cross_validation(
        "In 5-fold cross-validation, each sample is in "
        "training once.")
    assert found[0]["kind"] == "wrong_times_trained"
    assert "how often the sample is tested" in \
        found[0]["detail"]


def test_models_trained():
    assert _kinds(
        "In 5-fold cross-validation, 5 models are "
        "trained.") == [None]
    found = extract_cross_validation(
        "In 5-fold cross-validation, 1 model is trained.")
    assert found[0]["kind"] == "wrong_models_trained"
    assert "fresh model per fold" in found[0]["detail"]
    found = extract_cross_validation(
        "In 5-fold cross-validation, 4 models are trained.")
    assert found[0]["kind"] == "wrong_models_trained"
    assert "k-1" in found[0]["detail"]


def test_uneven_folds():
    # 103 / 5: folds of 20 or 21, training sets of 82 or 83.
    base = "5-fold cross-validation on 103 rows: "
    assert _kinds(base + "each fold has 20 rows.") == [None]
    assert _kinds(base + "each fold has 21 rows.") == [None]
    assert _kinds(
        base + "each model trains on 82 rows.") == [None]
    assert _kinds(
        base + "each model trains on 83 rows.") == [None]
    found = extract_cross_validation(
        base + "each fold has 25 rows.")
    assert found[0]["kind"] == "wrong_fold_size"
    assert "20 or 21" in found[0]["detail"]
    assert "differ by at most 1" in found[0]["detail"]


def test_invalid_configuration_and_loocv():
    found = extract_cross_validation(
        "10-fold cross-validation on 8 rows: each fold "
        "has 1 row.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "more folds than rows" in found[0]["detail"]
    found = extract_cross_validation(
        "1-fold cross-validation on 100 rows: each fold "
        "has 100 rows.")
    assert found[0]["kind"] == "invalid_configuration"
    # LOOCV implies k = N: folds of 1, N models.
    assert _kinds(
        "Leave-one-out cross-validation on 50 rows: each "
        "fold has 1 row and 50 models are trained.") == \
        [None, None]
    found = extract_cross_validation(
        "LOOCV on 50 rows with k = 5: each fold has "
        "1 row.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "k = 50" in found[0]["detail"]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "k-fold cross-validation with k=5 on a dataset "
        "of 1,000: validation fold is 200.") == [None]
    assert _kinds(
        "Cross-validation with N = 1,000 and k = 5: "
        "fold size is 200.") == [None]
    assert _kinds(
        "5 folds on 1,000 samples: training set has "
        "800 samples.") == [None]
    assert _kinds("The recipe fold has 200 rows.") == []
    assert _kinds("Hello, the answer is 42.") == []
    # Repeated CV genuinely tests each sample k times.
    assert _kinds(
        "Repeated 5-fold cross-validation: each sample "
        "is tested 5 times.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["cv"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = cross_validation(traces)
    assert report["verdict"] == "errors_found"
    assert report["cross_validation_claims_checked"] == 2
    assert report["cross_validation_claims_correct"] == 1
    assert report["cross_validation_error_rate"] == 0.5
    assert report["by_kind"]["wrong_training_size"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert cross_validation(
        traces, tag="cv")["total_traces"] == 1
    empty = cross_validation([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_cross_validation_claims"
    assert empty["cross_validation_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/cross-validation").json()
        assert "cross_validation_claims_checked" in body
        assert "wrong_training_size" in body["by_kind"]
