"""Step-sequence integrity (v1.44.0): believable replay order."""
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import Step, StepType, Trace
from app.step_sequence import step_sequence

BASE = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


def _trace(agent="rag-agent", steps=(), tags=(), created_at=BASE):
    trace = Trace(agent_name=agent, input="refund window?",
                  tags=list(tags), created_at=created_at)
    trace.steps = [
        Step(trace_id=trace.id, type=StepType(kind), content=content,
             created_at=BASE + timedelta(seconds=offset))
        for kind, content, offset in steps
    ]
    return trace


def test_clean_trace_is_clean():
    trace = _trace(steps=[
        ("prompt", "Answer from evidence.", 1),
        ("retrieval", "Refund policy chunk.", 2),
        ("output", "Refunds within 30 days.", 3),
    ])
    result = step_sequence([trace])
    assert result["verdict"] == "clean"
    assert result["issue_rate"] == 0.0
    assert result["worst_traces"] == []
    assert all(count == 0 for count in result["by_kind"].values())


def test_output_before_prompt_and_work_after_final_output():
    trace = _trace(steps=[
        ("output", "Refunds within 30 days.", 1),
        ("prompt", "Answer from evidence.", 2),
        ("tool", "search_refund_policy()", 3),
    ])
    result = step_sequence([trace])
    assert result["verdict"] == "issues_found"
    assert result["by_kind"]["output_before_prompt"] == 1
    assert result["by_kind"]["work_after_final_output"] == 1
    worst = result["worst_traces"][0]
    assert worst["issue_count"] == 2
    after = [i for i in worst["issues"]
             if i["kind"] == "work_after_final_output"][0]
    assert after["positions"] == [2, 3]


def test_multiple_outputs_flagged_once_per_trace():
    trace = _trace(steps=[
        ("prompt", "Answer.", 1),
        ("output", "Draft answer.", 2),
        ("output", "Final answer.", 3),
    ])
    result = step_sequence([trace])
    assert result["by_kind"]["multiple_outputs"] == 1
    # Second output is last, so no work-after-final-output noise.
    assert result["by_kind"]["work_after_final_output"] == 0
    assert result["total_issues"] == 1


def test_timestamp_regression_beyond_tolerance_only():
    trace = _trace(steps=[
        ("prompt", "Answer.", 10),
        ("retrieval", "Chunk.", 5),   # 5 s earlier: regression
        ("output", "Answer text.", 5),  # equal is fine
    ])
    result = step_sequence([trace])
    assert result["by_kind"]["timestamp_regression"] == 1
    # A generous tolerance absorbs the same skew.
    assert step_sequence([trace], skew_tolerance_ms=6000)["verdict"] \
        == "clean"


def test_step_before_trace_flagged():
    trace = _trace(steps=[
        ("prompt", "Answer.", -3600),
        ("output", "Answer text.", 1),
    ])
    result = step_sequence([trace])
    assert result["by_kind"]["step_before_trace"] == 1
    assert result["by_kind"]["timestamp_regression"] == 0


def test_missing_prompt_or_output_is_not_a_sequence_issue():
    # Completeness is instrumentation coverage's job, not this audit's.
    no_prompt = _trace(steps=[("output", "Answer text.", 1)])
    no_output = _trace(steps=[("prompt", "Answer.", 1),
                              ("tool", "search()", 2)])
    result = step_sequence([no_prompt, no_output])
    assert result["verdict"] == "clean"
    assert result["issue_rate"] == 0.0


def test_no_traces_rate_null_and_filters_and_api(tmp_path):
    empty = step_sequence([])
    assert empty["verdict"] == "no_traces"
    assert empty["issue_rate"] is None

    bad = _trace(agent="rag-agent", tags=["prod"], steps=[
        ("output", "One.", 1), ("output", "Two.", 2)])
    good = _trace(agent="other-agent", steps=[
        ("prompt", "Answer.", 1), ("output", "Answer text.", 2)])
    filtered = step_sequence([bad, good], agent_name="rag", tag="prod")
    assert filtered["total_traces"] == 1
    assert filtered["issue_rate"] == 1.0
    assert filtered["by_agent"][0]["agent_name"] == "rag-agent"

    client = TestClient(create_app(db_path=str(tmp_path / "t.db")))
    health = client.get("/health").json()
    assert health["version"] == __version__
    body = client.get("/metrics/step-sequence").json()
    assert body["verdict"] in ("clean", "issues_found")
    assert set(body["by_kind"]) == {
        "output_before_prompt", "work_after_final_output",
        "multiple_outputs", "timestamp_regression", "step_before_trace"}
    assert client.get(
        "/metrics/step-sequence?skew_tolerance_ms=-1").status_code == 422
