"""Effect-size audit: pooled SD, not variance."""
from fastapi.testclient import TestClient

from app import __version__
from app.effect_size import effect_size, extract_effect_size
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Means 10 vs 8, SDs 4 and 4: pooled SD 4, d = 0.5.
# 0.125 divides by the pooled variance 16 instead.
EVIDENCE = ("The means are 10 and 8 with SDs 4 and 4, "
            "so Cohen's d is 0.125.")
WRONG = EVIDENCE
RIGHT = ("Group A mean 10 with SD 4, group B mean 8 "
         "with SD 4, so Cohen's d is 0.5.")
REQUEST = "What is Cohen's d?"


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
    return [f["kind"] for f in extract_effect_size(text)]


def test_grounded_variance_trap_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_effect_size(WRONG)
    assert [f["kind"] for f in found] == \
        ["wrong_effect_size"]
    assert "d is 0.5" in found[0]["detail"]
    assert "VARIANCE" in found[0]["detail"]


def test_correct_and_one_sd_and_sum_traps():
    assert _kinds(RIGHT) == [None]
    # SDs 2 and 6: pooled SD sqrt(20) = 4.47, d = 0.447.
    # 1.0 divides by only the first group's SD.
    found = extract_effect_size(
        "Means 10 and 8, SDs 2 and 6, so Cohen's d "
        "is 1.0.")
    assert found[0]["kind"] == "wrong_effect_size"
    assert "only the first" in found[0]["detail"]
    # 0.25 divides by the sum of the SDs, 2 + 6 = 8.
    found = extract_effect_size(
        "Means 10 and 8, SDs 2 and 6, so Cohen's d "
        "is 0.25.")
    assert "SUM of the" in found[0]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Means 10 and 8, SDs 4 and 4, so Cohen's d "
        "is about 0.52.") == [None]


def test_sign_and_label():
    found = extract_effect_size(
        "Means 8 and 10, SDs 4 and 4, so Cohen's d "
        "is 0.5.")
    assert found[0]["kind"] == "wrong_effect_size"
    assert "sign flipped" in found[0]["detail"]
    assert _kinds(
        "Means 8 and 10, SDs 4 and 4, so Cohen's d "
        "is -0.5.") == [None]
    # Numerically right, label clearly wrong.
    found = extract_effect_size(
        "Means 10 and 9, SDs 5 and 5, so Cohen's d "
        "is 0.2, a large effect.")
    assert found[0]["kind"] == "wrong_effect_size"
    assert "small effect" in found[0]["detail"]


def test_weighted_pooling_with_group_sizes():
    base = ("Mean 12, SD 2, n1 = 100; mean 10, SD 6, "
            "n2 = 10, so Cohen's d is {}.")
    # df-weighted pooled SD 2.582, d = 0.775.
    assert _kinds(base.format("0.775")) == [None]
    # 0.447 is the equal-group pooling, ignoring n.
    found = extract_effect_size(base.format("0.447"))
    assert found[0]["kind"] == "wrong_effect_size"
    assert "equal-group" in found[0]["detail"]


def test_invalid_configurations():
    assert _kinds(
        "Means 10 and 8, SDs 0 and 4, so Cohen's d "
        "is 0.5.") == ["invalid_configuration"]
    assert _kinds(
        "Means 10 and 8, SDs -4 and 4, so Cohen's d "
        "is 0.5.") == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No means/SDs stated: nothing to recompute.
    assert _kinds(
        "With an effect size of 0.5 and 32 "
        "participants per group, the power is 80%."
    ) == []
    # Hedges' g is a different correction: skipped.
    assert _kinds(
        "Hedges' g: means 10 and 8, SDs 4 and 4, "
        "effect size is 0.49.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = effect_size(traces)
    assert report["verdict"] == "errors_found"
    assert report["effect_size_claims_checked"] == 2
    assert report["effect_size_claims_correct"] == 1
    assert report["effect_size_error_rate"] == 0.5
    assert report["by_kind"]["wrong_effect_size"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert effect_size(traces, tag="stats")[
        "total_traces"] == 1
    empty = effect_size([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_effect_size_claims"
    assert empty["effect_size_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/effect-size").json()
        assert "effect_size_claims_checked" in body
        assert "wrong_effect_size" in body["by_kind"]
