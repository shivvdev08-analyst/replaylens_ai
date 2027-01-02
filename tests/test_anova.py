"""ANOVA audit: F is MSB/MSW, not SSB/SSW."""
from fastapi.testclient import TestClient

from app import __version__
from app.anova import anova, extract_anova
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Means 10/12/14, SDs 4/4/4, n=25 each: grand mean 12,
# SSB 200, SSW 1152, MSB 100, MSW 16, F 6.25 on
# df (2, 72), p 0.0031, eta-squared 0.148. Claimed
# F = 0.17 is SSB/SSW (df division skipped).
EVIDENCE = ("ANOVA: group means 10, 12 and 14, SDs 4, 4 and "
            "4, n = 25 per group, so F = 0.17.")
WRONG = EVIDENCE
RIGHT = ("ANOVA: group means 10, 12 and 14, SDs 4, 4 and 4, "
         "n = 25 per group, so F(2, 72) = 6.25, "
         "p = 0.0031, eta-squared = 0.148.")
REQUEST = "What is the ANOVA result?"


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
    return [f["kind"] for f in extract_anova(text)]


def test_grounded_ssb_over_ssw_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_anova(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_f_statistic"]
    assert "F is 6.25" in found[0]["detail"]
    assert "SSB/SSW" in found[0]["detail"]


def test_correct_f_df_p_and_eta():
    assert _kinds(RIGHT) == [None, None, None, None, None]
    # Eta-squared as SSB/SSW named.
    found = extract_anova(
        "Group means 10, 12 and 14, SDs 4, 4 and 4, "
        "n = 25 per group, eta-squared = 0.174.")
    assert [f["kind"] for f in found] == [
        "wrong_eta_squared"]
    assert "TOTAL" in found[0]["detail"]
    # df within as N-1 named; df between as k named.
    found = extract_anova(
        "Group means 10, 12 and 14, SDs 4, 4 and 4, "
        "n = 25 per group, F(3, 74) = 6.25.")
    assert [f["kind"] for f in found] == [
        None, "wrong_degrees_of_freedom",
        "wrong_degrees_of_freedom"]
    assert "number of groups" in found[1]["detail"]
    assert "N - 1" in found[2]["detail"]
    assert _kinds(
        "Group means 10, 12 and 14, SDs 4, 4 and 4, "
        "n = 25 per group, p > 0.05."
    ) == ["wrong_p_value"]


def test_inverted_f_and_unequal_groups():
    # MSW/MSB = 0.16 named as inverted.
    found = extract_anova(
        "Group means 10, 12 and 14, SDs 4, 4 and 4, "
        "n = 25 per group, F = 0.16.")
    assert found[0]["kind"] == "wrong_f_statistic"
    assert "inverted" in found[0]["detail"]
    # Unequal sizes: means 10/20, SDs 5/5, sizes 10/30.
    # Grand 17.5, SSB 750, SSW 950, F = 750/25 = 30.
    assert _kinds(
        "Group means 10 and 20, SDs 5 and 5, group "
        "sizes 10 and 30, F(1, 38) = 30, p < 0.001."
    ) == [None, None, None, None]


def test_invalid_configurations():
    assert _kinds(
        "Group means 10, 12 and 14, SDs 4, 0 and 4, "
        "n = 25 per group, F = 6.25."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Group means 10, 12 and 14, SDs 4 and 4, "
        "n = 25 per group, F = 6.25."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Group means 10, 12 and 14, SDs 4, 4 and 4, "
        "n = 1 per group, F = 6.25."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Group means 10, 12 and 14, SDs 4, 4 and 4, "
        "n = 25 per group, p = 1.5."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No group stats stated: nothing to recompute.
    assert _kinds("The ANOVA was significant.") == []
    # Two-way ANOVA uses different sums: skipped.
    assert _kinds(
        "Two-way ANOVA: group means 10, 12 and 14, "
        "SDs 4, 4 and 4, n = 25 per group, "
        "F = 0.17.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = anova(traces)
    assert report["verdict"] == "errors_found"
    assert report["anova_claims_checked"] == 6
    assert report["anova_claims_correct"] == 5
    assert report["anova_error_rate"] == 0.167
    assert report["by_kind"]["wrong_f_statistic"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert anova(traces, tag="stats")[
        "total_traces"] == 1
    empty = anova([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_anova_claims"
    assert empty["anova_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/anova").json()
        assert "anova_claims_checked" in body
        assert "wrong_f_statistic" in body["by_kind"]
