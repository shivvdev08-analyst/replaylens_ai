"""Evidence utilisation (v1.32.0): retrieved chunks vs answer use."""
from fastapi.testclient import TestClient

from app import __version__
from app.evidence import evidence_utilisation
from app.main import create_app
from app.models import Step, StepType, Trace

REFUND = "Customers can request a refund within 30 days of purchase."
SHIPPING = "Standard shipping takes five business days for domestic orders."
WARRANTY = "The warranty covers manufacturing defects for two years."


def _trace(agent, content, chunks, tags=None):
    trace = Trace(agent_name=agent, input="question", tags=tags or [])
    trace.steps = [Step(trace_id=trace.id, type=StepType.output,
                        content=content, evidence_chunks=chunks)]
    return trace


def test_used_and_unused_chunks_counted():
    trace = _trace(
        "rag-agent",
        "You can request a refund within 30 days of purchase.",
        [REFUND, SHIPPING, WARRANTY],
    )
    result = evidence_utilisation([trace])
    assert result["total_chunks"] == 3
    assert result["used_chunks"] == 1
    assert result["unused_chunks"] == 2
    assert result["utilisation_rate"] == round(1 / 3, 3)
    assert result["steps_with_evidence"] == 1
    assert result["steps_without_evidence"] == 0
    assert result["most_unused_steps"][0]["unused_chunks"] == 2


def test_single_shared_word_is_not_use():
    # "refund" alone is a domain term, not evidence the chunk was used.
    trace = _trace("rag-agent", "Your refund is approved.",
                   ["Refund policy details are published separately."])
    result = evidence_utilisation([trace])
    assert result["used_chunks"] == 0
    assert result["utilisation_rate"] == 0


def test_short_chunk_needs_one_token():
    trace = _trace("rag-agent", "Refunds take 30 days.",
                   ["30 days", SHIPPING])
    result = evidence_utilisation([trace])
    assert result["used_chunks"] == 1


def test_no_evidence_is_null_not_zero():
    trace = _trace("bare-agent", "An answer with no retrieval.", [])
    result = evidence_utilisation([trace])
    assert result["utilisation_rate"] is None
    assert result["avg_chunk_coverage"] is None
    assert result["steps_without_evidence"] == 1
    assert result["by_agent"][0]["utilisation_rate"] is None
    assert result["most_unused_steps"] == []


def test_empty_and_filters():
    empty = evidence_utilisation([])
    assert empty["output_steps"] == 0
    assert empty["utilisation_rate"] is None
    assert empty["avg_chunks_per_output_step"] is None

    traces = [
        _trace("rag-agent", "Request a refund within 30 days.",
               [REFUND], tags=["prod"]),
        _trace("other-agent", "Shipping takes five business days.",
               [SHIPPING, WARRANTY]),
    ]
    assert evidence_utilisation(
        traces, agent_name="RAG")["total_traces"] == 1
    tagged = evidence_utilisation(traces, tag="prod")
    assert tagged["total_traces"] == 1
    assert tagged["utilisation_rate"] == 1.0
    # Worst utilisation first; full-use agent last.
    agents = evidence_utilisation(traces)["by_agent"]
    assert [a["agent_name"] for a in agents] == ["other-agent", "rag-agent"]


def test_endpoint_and_version():
    client = TestClient(create_app(seed=False))
    trace_id = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "refund window?",
    }).json()["id"]
    client.post(f"/traces/{trace_id}/steps", json={
        "type": "output",
        "content": "You can request a refund within 30 days of purchase.",
        "evidence_chunks": [REFUND, SHIPPING],
    })
    body = client.get("/metrics/evidence").json()
    assert body["total_chunks"] == 2
    assert body["used_chunks"] == 1
    assert body["utilisation_rate"] == 0.5
    assert client.get(
        "/metrics/evidence", params={"limit": 0}).status_code == 422
    assert client.get("/health").json()["version"] == __version__
