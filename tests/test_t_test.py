"""T-test audit: t is not Cohen's d."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.t_test import extract_t_test, t_test

# Means 10 vs 8, SDs 4/4, n 25/25: SE 1.131, t 1.77,
# df 48, p 0.083 two-sided. t = 0.5 is Cohen's d.
EVIDENCE = ("The means are 10 and 8 with SDs 4 and 4, "
            "n1 = 25 and n2 = 25, so t = 0.5.")
WRONG = EVIDENCE
RIGHT = ("Means 10 and 8, SDs 4 and 4, n1 = 25, "
         "n2 = 25, so t(48) = 1.77, p = 0.083.")
REQUEST = "What are the means and SDs?"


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
    return [f["kind"] for f in extract_t_test(text)]


def test_grounded_d_as_t_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_t_test(WRONG)
    assert [f["kind"] for f in found] == \
        ["wrong_t_statistic"]
    assert "t is 1.767767" in found[0]["detail"]
    assert "Cohen's d" in found[0]["detail"]


def test_correct_df_and_p_traps():
    # t, df (in parentheses) and p all correct.
    assert _kinds(RIGHT) == [None, None, None]
    # df = 50 forgets the -2; p = 0.042 is one-sided.
    found = extract_t_test(
        "Means 10 and 8, SDs 4 and 4, 25 per group, "
        "so t = 1.77, df = 50, p = 0.042.")
    assert [f["kind"] for f in found] == [
        None, "wrong_degrees_of_freedom",
        "wrong_p_value"]
    assert "n1 + n2" in found[1]["detail"]
    assert "one-sided" in found[2]["detail"]
    # Inequality p claims checked as inequalities.
    assert _kinds(
        "Means 10 and 8, SDs 4 and 4, n1 = 25, "
        "n2 = 25, so p < 0.05.") == ["wrong_p_value"]
    assert _kinds(
        "Means 10 and 8, SDs 4 and 4, n1 = 25, "
        "n2 = 25, so p > 0.05.") == [None]


def test_welch_and_sign():
    # Welch: SE sqrt(4/10 + 36/10) = 2, t = 1,
    # df = 10.98, not the pooled 18.
    assert _kinds(
        "Means 10 and 8, SDs 2 and 6, n1 = 10, "
        "n2 = 10, Welch t = 1.0, df = 11.0."
    ) == [None, None]
    found = extract_t_test(
        "Means 10 and 8, SDs 2 and 6, n1 = 10, "
        "n2 = 10, Welch t = 1.0, df = 18.")
    assert found[1]["kind"] == \
        "wrong_degrees_of_freedom"
    assert "pooled-test df" in found[1]["detail"]
    # Sign flipped against the stated mean order.
    found = extract_t_test(
        "Means 8 and 10, SDs 4 and 4, n1 = 25, "
        "n2 = 25, so t = 1.77.")
    assert found[0]["kind"] == "wrong_t_statistic"
    assert "sign flipped" in found[0]["detail"]


def test_invalid_configurations():
    assert _kinds(
        "Means 10 and 8, SDs 0 and 4, n1 = 25, "
        "n2 = 25, so t = 1.0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Means 10 and 8, SDs 4 and 4, n1 = 1, "
        "n2 = 25, so t = 1.0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Means 10 and 8, SDs 4 and 4, n1 = 25, "
        "n2 = 25, so p = 1.5."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No means/SDs/sizes stated: nothing to recompute.
    assert _kinds("The t-test was significant.") == []
    # Paired tests use a different SE: skipped.
    assert _kinds(
        "Paired test: means 10 and 8, SDs 4 and 4, "
        "n1 = 25, n2 = 25, so t = 0.5.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = t_test(traces)
    assert report["verdict"] == "errors_found"
    assert report["t_test_claims_checked"] == 4
    assert report["t_test_claims_correct"] == 3
    assert report["t_test_error_rate"] == 0.25
    assert report["by_kind"]["wrong_t_statistic"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert t_test(traces, tag="stats")[
        "total_traces"] == 1
    empty = t_test([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_t_test_claims"
    assert empty["t_test_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/t-test").json()
        assert "t_test_claims_checked" in body
        assert "wrong_t_statistic" in body["by_kind"]
