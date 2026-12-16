"""Evidence contradictions (v1.42.0): chunks that disagree with each other."""
from fastapi.testclient import TestClient

from app.evidence_contradictions import evidence_contradictions
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

REFUND_30 = "Customers can request a refund within 30 days of purchase."
REFUND_14 = "Customers can request a refund within 14 days of purchase."
REFUND_CANNOT = "Customers cannot request a refund within 30 days of purchase."


def _trace(agent="rag-agent", chunks=(), tags=(), judge_passed=None,
           content="Refunds are available within 30 days."):
    trace = Trace(agent_name=agent, input="refund window?", tags=list(tags))
    step = Step(trace_id=trace.id, type=StepType.output, content=content,
                evidence_chunks=list(chunks))
    if judge_passed is not None:
        step.judge_result = JudgeResult(step_id=step.id, passed=judge_passed,
                                        groundedness_score=0.9)
    trace.steps = [step]
    return trace


def test_quantity_conflict_across_chunks():
    result = evidence_contradictions([_trace(chunks=[REFUND_30, REFUND_14],
                                             judge_passed=True)])
    assert result["verdict"] == "contradictions_found"
    assert result["steps_checked"] == 1
    assert result["steps_with_contradictions"] == 1
    assert result["contradiction_rate"] == 1.0
    assert result["by_kind"] == {"negation_conflict": 0,
                                 "quantity_conflict": 1}
    worst = result["worst_steps"][0]
    # The answer passed judging by quoting one side -- that is the point.
    assert worst["judge_passed"] is True
    example = worst["examples"][0]
    assert (example["chunk_a"], example["chunk_b"]) == (1, 2)
    assert "30 days" in example["detail"]
    assert "14 days" in example["detail"]


def test_negation_conflict_across_chunks():
    result = evidence_contradictions(
        [_trace(chunks=[REFUND_30, REFUND_CANNOT])])
    assert result["by_kind"]["negation_conflict"] == 1
    assert result["by_kind"]["quantity_conflict"] == 0
    assert result["worst_steps"][0]["judge_passed"] is None


def test_equal_quantity_in_different_units_is_not_a_conflict():
    hours = "Customers can request a refund within 720 hours of purchase."
    result = evidence_contradictions([_trace(chunks=[REFUND_30, hours])])
    assert result["verdict"] == "clean"
    assert result["contradiction_rate"] == 0.0
    assert result["worst_steps"] == []


def test_extra_quantity_omitted_by_other_chunk_is_not_a_conflict():
    both = ("Customers can request a refund within 30 days of purchase "
            "and shipping takes 7 days.")
    result = evidence_contradictions([_trace(chunks=[both, REFUND_30])])
    assert result["total_contradictions"] == 0


def test_rule_and_exception_within_one_chunk_not_compared():
    chunk = REFUND_30 + " " + REFUND_CANNOT
    other = "Gift cards never expire and keep their full balance."
    result = evidence_contradictions([_trace(chunks=[chunk, other])])
    assert result["total_contradictions"] == 0


def test_unrelated_chunks_and_duplicates_are_clean():
    shipping = "Standard shipping delivery takes 7 days to arrive."
    result = evidence_contradictions(
        [_trace(chunks=[REFUND_30, shipping]),
         _trace(chunks=[REFUND_30, REFUND_30])])
    assert result["verdict"] == "clean"
    assert result["steps_checked"] == 2


def test_no_multi_chunk_steps_is_null_not_clean():
    result = evidence_contradictions(
        [_trace(chunks=[REFUND_30]), _trace(chunks=[])])
    assert result["verdict"] == "no_multi_chunk_steps"
    assert result["steps_checked"] == 0
    assert result["contradiction_rate"] is None
    assert result["by_agent"][0]["contradiction_rate"] is None


def test_agent_and_tag_filters_and_null_rate_sorts_last():
    traces = [
        _trace(agent="bad-rag", chunks=[REFUND_30, REFUND_14],
               tags=["prod"]),
        _trace(agent="quiet-rag", chunks=[REFUND_30]),
        _trace(agent="good-rag", chunks=[REFUND_30, REFUND_30],
               tags=["prod"]),
    ]
    result = evidence_contradictions(traces)
    assert [a["agent_name"] for a in result["by_agent"]] == [
        "bad-rag", "good-rag", "quiet-rag"]
    assert evidence_contradictions(
        traces, agent_name="BAD")["total_traces"] == 1
    tagged = evidence_contradictions(traces, tag="prod")
    assert tagged["total_traces"] == 2
    assert tagged["traces_with_contradictions"] == 1


def test_endpoint_and_overlap_validation():
    client = TestClient(create_app(seed=False))
    created = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "refund window?"})
    trace_id = created.json()["id"]
    client.post(f"/traces/{trace_id}/steps", json={
        "type": "output",
        "content": "Refunds are available within 30 days.",
        "evidence_chunks": [REFUND_30, REFUND_14],
    })
    body = client.get("/metrics/evidence-contradictions").json()
    assert body["verdict"] == "contradictions_found"
    assert body["by_kind"]["quantity_conflict"] == 1
    assert client.get(
        "/metrics/evidence-contradictions?min_overlap=1.5"
    ).status_code == 422
    assert client.get(
        "/metrics/evidence-contradictions?limit=0").status_code == 422
