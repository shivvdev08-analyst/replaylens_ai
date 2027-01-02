"""Repeat-run flakiness (v1.32.0): same input, inconsistent verdicts."""
from fastapi.testclient import TestClient

from app import __version__
from app.flakiness import flakiness
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

Q = "What is the refund policy?"


def _run(agent="qa-agent", question=Q, answer="Refund within 30 days.",
         passed=True, groundedness=0.9, latency=100, tags=None):
    trace = Trace(agent_name=agent, input=question, tags=tags or [])
    step = Step(trace_id=trace.id, type=StepType.output, content=answer,
                latency_ms=latency, cost=0.001)
    if passed is not None:
        step.judge_result = JudgeResult(
            step_id=step.id, groundedness_score=groundedness,
            passed=passed)
    trace.steps = [step]
    return trace


def test_inconsistent_group_flagged_with_minority_share():
    runs = [_run(), _run(), _run(answer="Refund within 90 days.",
                                 passed=False, groundedness=0.3)]
    result = flakiness(runs)
    assert result["repeated_groups"] == 1
    assert result["inconsistent_groups"] == 1
    assert result["inconsistent_group_rate"] == 1.0
    group = result["groups"][0]
    assert group["runs"] == 3 and group["passed_runs"] == 2
    assert group["flagged_runs"] == 1
    assert group["inconsistency"] == round(1 / 3, 3)
    assert group["distinct_answers"] == 2
    assert group["groundedness"]["spread"] == 0.6


def test_stable_group_zero_inconsistency():
    result = flakiness([_run(), _run()])
    group = result["groups"][0]
    assert group["inconsistent"] is False
    assert group["inconsistency"] == 0
    assert result["inconsistent_group_rate"] == 0


def test_normalisation_groups_case_and_punctuation():
    runs = [_run(question="What is the refund policy?"),
            _run(question="  what is the refund policy  ")]
    assert flakiness(runs)["repeated_groups"] == 1
    # A paraphrase is a different group: no repeat, no flakiness claim.
    other = [_run(), _run(question="How do refunds work?")]
    assert flakiness(other)["repeated_groups"] == 0
    assert flakiness(other)["inconsistent_group_rate"] is None


def test_unjudged_runs_never_count_as_verdict():
    result = flakiness([_run(), _run(passed=None)])
    group = result["groups"][0]
    assert group["judged_runs"] == 1 and group["unjudged_runs"] == 1
    assert group["inconsistency"] is None  # one verdict can't disagree
    assert result["comparable_groups"] == 0
    assert result["inconsistent_group_rate"] is None


def test_filters_min_runs_and_sorting():
    runs = ([_run(), _run(passed=False)]  # inconsistent, sorts first
            + [_run(agent="stable-agent"), _run(agent="stable-agent"),
               _run(agent="stable-agent")]
            + [_run(question="One-off question?")])
    result = flakiness(runs)
    assert result["groups"][0]["agent_name"] == "qa-agent"
    assert flakiness(runs, agent_name="STABLE")["repeated_groups"] == 1
    assert flakiness(runs, min_runs=3)["repeated_groups"] == 1
    tagged = [_run(tags=["prod"]), _run(tags=["prod"], passed=False),
              _run(), _run()]
    assert flakiness(tagged, tag="prod")["total_traces"] == 2


def test_endpoint_and_version():
    client = TestClient(create_app(seed=False))
    assert client.get("/health").json()["version"] == __version__
    empty = client.get("/metrics/flakiness").json()
    assert empty["repeated_groups"] == 0
    assert empty["inconsistent_group_rate"] is None
    assert client.get("/metrics/flakiness?min_runs=1").status_code == 422
