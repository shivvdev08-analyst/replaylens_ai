"""Duplicate evidence (v1.38.0): same chunk twice in one answer."""
from fastapi.testclient import TestClient

from app import __version__
from app.evidence_duplicates import evidence_duplicates
from app.main import create_app
from app.models import Step, StepType, Trace

REFUND = "Customers can request a full refund within 30 days of purchase."
SHIPPING = "Standard shipping takes five business days for domestic orders."


def _trace(agent, chunks, tags=None, content="An answer."):
    trace = Trace(agent_name=agent, input="question", tags=tags or [])
    trace.steps = [Step(trace_id=trace.id, type=StepType.output,
                        content=content, evidence_chunks=chunks)]
    return trace


def test_exact_duplicates_counted_once_each():
    # Three copies of one chunk = two redundant chunks, not three pairs.
    # Case/punctuation differences still count as exact after folding.
    trace = _trace("rag-agent", [
        REFUND, SHIPPING, REFUND.lower(), "  " + REFUND + "  ",
    ])
    result = evidence_duplicates([trace])
    assert result["total_chunks"] == 4
    assert result["redundant_chunks"] == 2
    assert result["exact_duplicates"] == 2
    assert result["near_duplicates"] == 0
    assert result["redundant_rate"] == 0.5
    assert result["steps_with_duplicates"] == 1
    assert result["redundant_chars"] > 0
    worst = result["worst_steps"][0]
    assert [d["index"] for d in worst["duplicates"]] == [2, 3]
    assert all(d["duplicates_index"] == 0 for d in worst["duplicates"])
    group = result["most_duplicated_chunks"][0]
    assert group["redundant_occurrences"] == 2
    assert group["traces"] == 1


def test_near_duplicate_overlapping_chunk():
    # Overlapping chunking windows: same long text plus a trailing
    # clause (Jaccard only clears 0.9 on realistically long chunks).
    long_chunk = (REFUND + " " + SHIPPING + " Refunds are paid back to "
                  "the original payment method used at checkout.")
    near = long_chunk[:-1] + " within seven days."
    result = evidence_duplicates([_trace("rag-agent", [long_chunk, near])])
    assert result["near_duplicates"] == 1
    assert result["exact_duplicates"] == 0
    dup = result["worst_steps"][0]["duplicates"][0]
    assert dup["kind"] == "near_duplicate"
    assert 0.9 <= dup["similarity"] < 1.0
    # A stricter threshold lets it pass as distinct.
    strict = evidence_duplicates(
        [_trace("rag-agent", [long_chunk, near])], threshold=0.99)
    assert strict["redundant_chunks"] == 0


def test_same_chunk_across_traces_is_reuse_not_waste():
    traces = [_trace("rag-agent", [REFUND]),
              _trace("rag-agent", [REFUND])]
    result = evidence_duplicates(traces)
    assert result["total_chunks"] == 2
    assert result["redundant_chunks"] == 0
    assert result["redundant_rate"] == 0


def test_short_fragments_do_not_near_match():
    # Fewer than five distinct tokens: no near-duplicate guessing.
    result = evidence_duplicates(
        [_trace("rag-agent", ["Refund policy applies",
                              "Refund policy applies today"])],
        threshold=0.5)
    assert result["redundant_chunks"] == 0


def test_no_evidence_is_null_not_zero():
    result = evidence_duplicates([_trace("bare-agent", [])])
    assert result["redundant_rate"] is None
    assert result["redundant_char_rate"] is None
    assert result["by_agent"][0]["redundant_rate"] is None
    empty = evidence_duplicates([])
    assert empty["output_steps"] == 0
    assert empty["redundant_rate"] is None
    assert empty["most_duplicated_chunks"] == []


def test_filters_and_agent_order():
    traces = [
        _trace("clean-agent", [REFUND, SHIPPING], tags=["prod"]),
        _trace("dupe-agent", [REFUND, REFUND]),
        _trace("bare-agent", []),
    ]
    assert evidence_duplicates(
        traces, agent_name="DUPE")["total_traces"] == 1
    tagged = evidence_duplicates(traces, tag="prod")
    assert tagged["total_traces"] == 1
    assert tagged["redundant_rate"] == 0
    # Worst redundancy first; no-evidence agent last, never worst/best.
    agents = evidence_duplicates(traces)["by_agent"]
    assert [a["agent_name"] for a in agents] == [
        "dupe-agent", "clean-agent", "bare-agent"]


def test_endpoint_and_version():
    client = TestClient(create_app(seed=False))
    trace_id = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "refund window?",
    }).json()["id"]
    client.post(f"/traces/{trace_id}/steps", json={
        "type": "output",
        "content": "You can request a refund within 30 days.",
        "evidence_chunks": [REFUND, SHIPPING, REFUND],
    })
    body = client.get("/metrics/evidence-duplicates").json()
    assert body["total_chunks"] == 3
    assert body["redundant_chunks"] == 1
    assert body["exact_duplicates"] == 1
    assert client.get("/metrics/evidence-duplicates",
                      params={"threshold": 0.2}).status_code == 422
    assert client.get("/metrics/evidence-duplicates",
                      params={"limit": 0}).status_code == 422
    assert client.get("/health").json()["version"] == __version__
