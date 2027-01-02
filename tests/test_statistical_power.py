"""Statistical-power audit: 32/group is a coin flip."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.statistical_power import (
    extract_statistical_power, statistical_power)

# d=0.5, alpha 0.05 two-sided: 32/group gives about
# 52% power, not 80% (80% needs about 63/group); at
# 64/group power is about 81%, beta 19%, one-sided 88%.
EVIDENCE = ("With an effect size of 0.5 and 32 "
            "participants per group at alpha 0.05, "
            "the power is 80%.")
WRONG = EVIDENCE
RIGHT = ("With an effect size of 0.5 and 64 "
         "participants per group at alpha 0.05, "
         "the power is 81%.")
REQUEST = "What is the statistical power?"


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
            for f in extract_statistical_power(text)]


def test_grounded_coin_flip_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_statistical_power(WRONG)
    assert [f["kind"] for f in found] == ["wrong_power"]
    assert "51.6" in found[0]["detail"]
    assert "per-group" in found[0]["detail"]


def test_achieved_power_traps():
    assert _kinds(RIGHT) == [None]
    # 19% is beta, not power.
    found = extract_statistical_power(
        RIGHT.replace("81%", "19%"))
    assert found[0]["kind"] == "wrong_power"
    assert "beta" in found[0]["detail"]
    # 88% is the one-sided power.
    found = extract_statistical_power(
        RIGHT.replace("81%", "88%"))
    assert "one-sided" in found[0]["detail"]
    # Stated one-sided: 88% is then correct.
    assert _kinds(
        "With an effect size of 0.5 and 64 participants "
        "per group at alpha 0.05 one-sided, the power "
        "is 88%.") == [None]


def test_required_n_per_group():
    base = ("For 80% power with an effect size of 0.5 "
            "at alpha 0.05, we need {} participants "
            "per group.")
    assert _kinds(base.format(63)) == [None]
    # Exact t value 64 also accepted.
    assert _kinds(base.format(64)) == [None]
    found = extract_statistical_power(base.format(32))
    assert found[0]["kind"] == "wrong_required_n"
    assert "factor of 2" in found[0]["detail"]
    found = extract_statistical_power(base.format(126))
    assert "total across both groups" in found[0]["detail"]
    # 90% power needs 85 per group.
    assert _kinds(
        "For 90% power with an effect size of 0.5 at "
        "alpha 0.05, we need 85 participants per "
        "group.") == [None]


def test_invalid_configurations():
    assert _kinds(
        "With an effect size of 0 and 64 participants "
        "per group, the power is 80%."
    ) == ["invalid_configuration"]
    assert _kinds(
        "With an effect size of 0.5 and 64 participants "
        "per group at alpha 1.5, the power is 80%."
    ) == ["invalid_configuration"]
    assert _kinds(
        "With an effect size of 0.5 and 1 participants "
        "per group, the power is 80%."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "With Cohen's d = 0.5 and n = 64 per group, "
        "the power is 0.81.") == [None]
    # No per-group n: nothing to recompute.
    assert _kinds(
        "With an effect size of 0.5, the power is "
        "80%.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = statistical_power(traces)
    assert report["verdict"] == "errors_found"
    assert report["statistical_power_claims_checked"] == 2
    assert report["statistical_power_claims_correct"] == 1
    assert report["statistical_power_error_rate"] == 0.5
    assert report["by_kind"]["wrong_power"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert statistical_power(traces, tag="stats")[
        "total_traces"] == 1
    empty = statistical_power([_trace([_out("Hello.")])])
    assert empty["verdict"] == \
        "no_statistical_power_claims"
    assert empty["statistical_power_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get(
            "/metrics/statistical-power").json()
        assert "statistical_power_claims_checked" in body
        assert "wrong_power" in body["by_kind"]
