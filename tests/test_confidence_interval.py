"""Confidence-interval audit: SE is not SD."""
from fastapi.testclient import TestClient

from app import __version__
from app.confidence_interval import (
    confidence_interval, extract_confidence_interval)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Mean 50, SD 10, n 100: SE 1, 95% margin 1.96,
# interval [48.04, 51.96]; [40, 60] is mean +/- SD,
# margin 19.6 is z x SD, 3.92 is the full width.
BASE = ("The mean is 50, the standard deviation is 10 "
        "and the sample size is 100, so ")
EVIDENCE = BASE + "the 95% confidence interval is [40, 60]."
WRONG = EVIDENCE
RIGHT = BASE + "the 95% confidence interval is [48.04, 51.96]."
REQUEST = "What is the 95% confidence interval?"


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
    return [f["kind"]
            for f in extract_confidence_interval(text)]


def test_grounded_sd_interval_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_confidence_interval(WRONG)
    assert [f["kind"] for f in found] == \
        ["wrong_confidence_interval"]
    assert "48.04" in found[0]["detail"]
    assert "mean - SD" in found[0]["detail"]


def test_se_margin_and_bounds():
    assert _kinds(RIGHT) == [None]
    assert _kinds(
        BASE + "the standard error is 1 and the margin "
        "of error is 1.96.") == [None, None]
    assert _kinds(BASE + "the estimate is 50 ± 1.96.") == [None]
    # SD quoted as the standard error.
    found = extract_confidence_interval(
        BASE + "the standard error is 10.")
    assert found[0]["kind"] == "wrong_standard_error"
    assert "sqrt(n)" in found[0]["detail"]
    # z x SD quoted as the margin; width as the margin.
    found = extract_confidence_interval(
        BASE + "the margin of error is 19.6.")
    assert found[0]["kind"] == "wrong_margin_of_error"
    assert "z x SD" in found[0]["detail"]
    found = extract_confidence_interval(
        BASE + "the margin of error is 3.92.")
    assert "full interval width" in found[0]["detail"]
    # One SE is roughly 68%, not the 95% bound.
    found = extract_confidence_interval(
        BASE + "the lower bound is 49.")
    assert found[0]["kind"] == "wrong_confidence_interval"
    assert "68%" in found[0]["detail"]


def test_confidence_levels():
    # 90% margin is 1.645 x SE = 1.64/1.645; 99% is 2.58.
    assert _kinds(
        BASE + "the 90% confidence interval is "
        "[48.36, 51.64].") == [None]
    assert _kinds(
        BASE + "the 99% margin of error is 2.58.") == [None]
    # The 95% margin quoted at 99% is wrong.
    found = extract_confidence_interval(
        BASE + "the 99% margin of error is 1.96.")
    assert found[0]["kind"] == "wrong_margin_of_error"


def test_invalid_configurations():
    found = extract_confidence_interval(
        BASE + "the confidence interval is [60, 40].")
    assert found[0]["kind"] == "invalid_configuration"
    found = extract_confidence_interval(
        BASE + "the margin of error is -1.96.")
    assert found[0]["kind"] == "invalid_configuration"
    found = extract_confidence_interval(
        "The mean is 50, the standard deviation is -10 "
        "and the sample size is 100, so the standard "
        "error is 1.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "never negative" in found[0]["detail"]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "Mean 50, SD 10, n = 100: the 95% CI is "
        "48.04 to 51.96.") == [None]
    # No inputs: nothing to recompute.
    assert _kinds("The confidence interval is [1, 2].") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = confidence_interval(traces)
    assert report["verdict"] == "errors_found"
    assert report["confidence_interval_claims_checked"] == 2
    assert report["confidence_interval_claims_correct"] == 1
    assert report["confidence_interval_error_rate"] == 0.5
    assert report["by_kind"]["wrong_confidence_interval"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert confidence_interval(
        traces, tag="stats")["total_traces"] == 1
    empty = confidence_interval([_trace([_out("Hello.")])])
    assert empty["verdict"] == \
        "no_confidence_interval_claims"
    assert empty["confidence_interval_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get(
            "/metrics/confidence-interval").json()
        assert "confidence_interval_claims_checked" in body
        assert "wrong_standard_error" in body["by_kind"]
