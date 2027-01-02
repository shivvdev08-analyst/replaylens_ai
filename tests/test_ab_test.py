"""A/B-test audit: lift is not percentage points."""
from fastapi.testclient import TestClient

from app import __version__
from app.ab_test import ab_test, extract_ab_test
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Control 400/10,000 = 4%, treatment 60/1,000 = 6%:
# absolute difference 2pp, relative uplift 50%, pooled
# z 3.01, two-sided p 0.0026 (one-sided 0.0013,
# unpooled z 2.58 / p 0.010).
BASE = ("Control: 400 conversions out of 10,000 "
        "visitors, treatment: 60 conversions out of "
        "1,000 visitors, so ")
EVIDENCE = BASE + "the uplift is 2%."
WRONG = EVIDENCE
RIGHT = BASE + "the uplift is 50%."
REQUEST = "What uplift did the treatment give?"


def _trace(steps, agent="experiment-agent", tags=()):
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
    return [f["kind"] for f in extract_ab_test(text)]


def test_grounded_pp_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_ab_test(WRONG)
    assert [f["kind"] for f in found] == ["wrong_uplift"]
    assert "0.5" in found[0]["detail"]
    assert "percentage points" in found[0]["detail"]


def test_uplift_absolute_and_rates():
    assert _kinds(RIGHT) == [None]
    assert _kinds(
        BASE + "the absolute difference is 2 "
        "percentage points and the control conversion "
        "rate is 4%.") == [None, None]
    assert _kinds(BASE + "a 2 percentage point "
                   "increase.") == [None]
    # Relative uplift quoted as the absolute difference.
    found = extract_ab_test(
        BASE + "the absolute difference is 50%.")
    assert found[0]["kind"] == \
        "wrong_absolute_difference"
    assert "relative uplift" in found[0]["detail"]
    # Other group's rate quoted as control rate.
    found = extract_ab_test(
        BASE + "the control conversion rate is 6%.")
    assert found[0]["kind"] == "wrong_conversion_rate"
    assert "treatment" in found[0]["detail"]
    # Ratio quoted as uplift.
    found = extract_ab_test(BASE + "the uplift is 150%.")
    assert "ratio" in found[0]["detail"]


def test_z_p_and_significance():
    assert _kinds(
        BASE + "the z-statistic is 3.01 and the "
        "p-value is 0.0026.") == [None, None]
    assert _kinds(
        BASE + "the one-sided p-value is 0.0013.") == [None]
    # One-sided p quoted as the (two-sided) p-value.
    found = extract_ab_test(BASE + "the p-value is 0.0013.")
    assert found[0]["kind"] == "wrong_p_value"
    assert "one-sided" in found[0]["detail"]
    # Unpooled z.
    found = extract_ab_test(
        BASE + "the z-statistic is 2.58.")
    assert found[0]["kind"] == "wrong_z_statistic"
    assert "unpooled" in found[0]["detail"]
    # p 0.0026 is significant at 5%, not at 0.1%.
    assert _kinds(
        BASE + "the result is statistically "
        "significant.") == [None]
    assert _kinds(
        BASE + "the result is not statistically "
        "significant at the 0.1% level.") == [None]
    found = extract_ab_test(
        BASE + "the result is not statistically "
        "significant.")
    assert found[0]["kind"] == "wrong_significance"


def test_invalid_configurations():
    found = extract_ab_test(BASE + "the p-value is 1.2.")
    assert found[0]["kind"] == "invalid_configuration"
    found = extract_ab_test(
        "Control: 50 conversions out of 40 visitors, "
        "treatment: 60 conversions out of 1,000 "
        "visitors, so the uplift is 50%.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "cannot exceed" in found[0]["detail"]
    # Zero control rate: relative uplift undefined.
    found = extract_ab_test(
        "Control had 0 conversions out of 100 visitors, "
        "treatment had 5 conversions out of 100 "
        "visitors, so the uplift is 500%.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "undefined" in found[0]["detail"]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "Control group had 400 conversions from 10000 "
        "users, treatment group had 60 conversions "
        "from 1000 users; relative uplift is 50%."
    ) == [None]
    # No counts: nothing to recompute.
    assert _kinds("The uplift is 50% here.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["exp"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = ab_test(traces)
    assert report["verdict"] == "errors_found"
    assert report["ab_test_claims_checked"] == 2
    assert report["ab_test_claims_correct"] == 1
    assert report["ab_test_error_rate"] == 0.5
    assert report["by_kind"]["wrong_uplift"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert ab_test(traces, tag="exp")["total_traces"] == 1
    empty = ab_test([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_ab_test_claims"
    assert empty["ab_test_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/ab-test").json()
        assert "ab_test_claims_checked" in body
        assert "wrong_uplift" in body["by_kind"]
