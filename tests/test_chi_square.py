"""Chi-square audit: df is not cells-1."""
from fastapi.testclient import TestClient

from app import __version__
from app.chi_square import chi_square, extract_chi_square
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# [[40,10],[20,30]]: expected [[30,20],[30,20]],
# chi-square 16.67, df 1, p 0.000045. Claimed 20 is
# the equal-split (25 per cell) value; df 3 is cells-1.
EVIDENCE = ("Observed [[40, 10], [20, 30]], so "
            "chi-square = 20, df = 3.")
WRONG = EVIDENCE
RIGHT = ("Observed [[40, 10], [20, 30]], expected "
         "[[30, 20], [30, 20]], so chi-square(1, "
         "N = 100) = 16.67, p < 0.001.")
REQUEST = "What is the chi-square result?"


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
    return [f["kind"] for f in extract_chi_square(text)]


def test_grounded_equal_split_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_chi_square(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_chi_square", "wrong_degrees_of_freedom"]
    assert "chi-square is 16.666667" in found[0]["detail"]
    assert "EQUAL split" in found[0]["detail"]
    assert "cells - 1" in found[1]["detail"]


def test_correct_expected_df_and_p():
    # Expected matrix, APA df and inequality p correct.
    assert _kinds(RIGHT) == [None, None, None, None]
    # Equal-split expected counts named.
    found = extract_chi_square(
        "Observed [[40, 10], [20, 30]], expected "
        "counts [[25, 25], [25, 25]].")
    assert [f["kind"] for f in found] == [
        "wrong_expected_counts"]
    assert "[[30, 20], [30, 20]]" in found[0]["detail"]
    # p at df = cells-1 quoted instead of df = 1.
    found = extract_chi_square(
        "Observed [[40, 10], [20, 30]], "
        "chi-square = 16.67, p = 0.00083.")
    assert [f["kind"] for f in found] == [
        None, "wrong_p_value"]
    assert "cells - 1" in found[1]["detail"]
    assert _kinds(
        "Observed [[40, 10], [20, 30]], p > 0.05."
    ) == ["wrong_p_value"]


def test_yates_and_larger_table():
    # Yates value 15.04 correct only when Yates stated.
    assert _kinds(
        "Observed [[40, 10], [20, 30]], Yates "
        "chi-square = 15.04.") == [None]
    found = extract_chi_square(
        "Observed [[40, 10], [20, 30]], "
        "chi-square = 15.04.")
    assert found[0]["kind"] == "wrong_chi_square"
    assert "Yates-corrected" in found[0]["detail"]
    # 2x3: expected 20 per cell, chi-square 20, df 2.
    assert _kinds(
        "Observed [[10, 20, 30], [30, 20, 10]], "
        "chi-square = 20, df = 2, p = 0.000045."
    ) == [None, None, None]
    # Dividing by O instead of E gives 20.83.
    found = extract_chi_square(
        "Observed [[40, 10], [20, 30]], "
        "chi-square = 20.83.")
    assert "OBSERVED count" in found[0]["detail"]


def test_invalid_configurations():
    assert _kinds(
        "Observed [[40, -10], [20, 30]], "
        "chi-square = 20.") == ["invalid_configuration"]
    assert _kinds(
        "Observed [[40.5, 10], [20, 30]], "
        "chi-square = 20.") == ["invalid_configuration"]
    assert _kinds(
        "Observed [[0, 0], [20, 30]], "
        "chi-square = 20.") == ["invalid_configuration"]
    assert _kinds(
        "Observed [[40, 10], [20, 30]], p = 1.5."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No table stated: nothing to recompute.
    assert _kinds("The chi-square test was "
                  "significant.") == []
    # Goodness-of-fit uses a different df: skipped.
    assert _kinds(
        "Goodness-of-fit: observed [[40, 10], "
        "[20, 30]], chi-square = 20, df = 3.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = chi_square(traces)
    assert report["verdict"] == "errors_found"
    assert report["chi_square_claims_checked"] == 6
    assert report["chi_square_claims_correct"] == 4
    assert report["chi_square_error_rate"] == 0.333
    assert report["by_kind"]["wrong_chi_square"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert chi_square(traces, tag="stats")[
        "total_traces"] == 1
    empty = chi_square([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_chi_square_claims"
    assert empty["chi_square_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/chi-square").json()
        assert "chi_square_claims_checked" in body
        assert "wrong_chi_square" in body["by_kind"]
