"""Repeated steps (v1.44.0): possible agent loops inside one run."""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import Step, StepType, Trace
from app.step_repeats import step_repeats


def _trace(agent="rag-agent", steps=(), tags=()):
    trace = Trace(agent_name=agent, input="refund window?", tags=list(tags))
    trace.steps = [
        Step(trace_id=trace.id, type=StepType(kind), content=content,
             latency_ms=latency, cost=cost)
        for kind, content, latency, cost in steps
    ]
    return trace


def _step(kind, content, latency=0, cost=0):
    return (kind, content, latency, cost)


def test_consecutive_tool_loop_counted_once_per_redundant_step():
    trace = _trace(steps=[
        _step("prompt", "Answer from evidence."),
        _step("tool", "search_refund_policy()", latency=100, cost=0.01),
        _step("tool", "search_refund_policy()", latency=120, cost=0.01),
        _step("tool", "Search refund policy!", latency=80, cost=0.01),
        _step("output", "Refunds within 30 days."),
    ])
    result = step_repeats([trace])
    assert result["verdict"] == "repeats_found"
    assert result["traces_with_repeats"] == 1
    assert result["repeat_rate"] == 1.0
    # Three copies = two redundant steps, never three pairs.
    assert result["redundant_steps"] == 2
    assert result["max_occurrences"] == 3
    assert result["longest_consecutive_run"] == 3
    # Only the redundant copies' reported latency/cost is wasted.
    assert result["wasted_latency_ms"] == 200
    assert result["wasted_cost_usd"] == 0.02
    group = result["worst_traces"][0]["groups"][0]
    assert group["type"] == "tool" and group["positions"] == [2, 3, 4]
    assert group["consecutive"] is True


def test_scattered_repeat_is_not_consecutive():
    trace = _trace(steps=[
        _step("tool", "check_order_status(42)"),
        _step("retrieval", "Refund policy chunk."),
        _step("tool", "check_order_status(42)"),
    ])
    group = step_repeats([trace])["worst_traces"][0]["groups"][0]
    assert group["positions"] == [1, 3]
    assert group["longest_consecutive_run"] == 1
    assert group["consecutive"] is False


def test_same_content_different_type_or_trace_is_not_a_repeat():
    # Prompt echoing the output text is not a loop, and the same tool
    # call in two different runs is normal reuse.
    a = _trace(steps=[_step("prompt", "Refund window?"),
                      _step("output", "Refund window?"),
                      _step("tool", "search()")])
    b = _trace(steps=[_step("tool", "search()")])
    result = step_repeats([a, b])
    assert result["verdict"] == "no_repeats"
    assert result["repeat_rate"] == 0.0
    assert result["worst_traces"] == []


def test_no_traces_rate_is_null_not_clean():
    result = step_repeats([])
    assert result["verdict"] == "no_traces"
    assert result["repeat_rate"] is None
    assert result["redundant_step_rate"] is None


def test_min_repeats_and_filters():
    trace = _trace(agent="rag-agent", tags=["prod"], steps=[
        _step("tool", "search()"), _step("tool", "search()")])
    other = _trace(agent="support-agent", steps=[
        _step("tool", "lookup()"), _step("tool", "lookup()"),
        _step("tool", "lookup()")])
    # A pair does not meet a min_repeats=3 bar; the triple does.
    strict = step_repeats([trace, other], min_repeats=3)
    assert strict["traces_with_repeats"] == 1
    assert strict["worst_traces"][0]["agent_name"] == "support-agent"
    assert step_repeats([trace, other],
                        agent_name="RAG")["total_traces"] == 1
    assert step_repeats([trace, other], tag="prod")["total_traces"] == 1
    assert step_repeats([trace, other],
                        tag="missing")["verdict"] == "no_traces"


def test_by_agent_worst_first():
    looping = _trace(agent="loopy", steps=[
        _step("tool", "search()"), _step("tool", "search()")])
    clean = _trace(agent="clean", steps=[_step("output", "Done.")])
    result = step_repeats([clean, looping])
    assert result["by_agent"][0]["agent_name"] == "loopy"
    assert result["by_agent"][0]["repeat_rate"] == 1.0
    assert result["by_agent"][1]["repeat_rate"] == 0.0


def test_endpoint_end_to_end():
    client = TestClient(create_app(seed=False))
    assert client.get("/health").json()["version"] == __version__
    empty = client.get("/metrics/step-repeats").json()
    assert empty["verdict"] == "no_traces" and empty["repeat_rate"] is None

    trace = client.post("/traces", json={
        "agent_name": "rag-agent",
        "input": "What is the refund window?"}).json()
    for _ in range(3):
        client.post(f"/traces/{trace['id']}/steps", json={
            "type": "tool", "content": "search_refund_policy()",
            "latency_ms": 50})
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": "Refunds within 30 days."})
    body = client.get("/metrics/step-repeats").json()
    assert body["verdict"] == "repeats_found"
    assert body["redundant_steps"] == 2
    assert body["wasted_latency_ms"] == 100
    assert body["worst_traces"][0]["trace_id"] == trace["id"]
    # Invalid min_repeats is rejected, not silently defaulted.
    assert client.get(
        "/metrics/step-repeats?min_repeats=1").status_code == 422
