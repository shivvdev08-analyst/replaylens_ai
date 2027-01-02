"""Pairwise trace diff (v1.12.0): POST /traces/compare diffs B against A."""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import Step, StepType, Trace
from app.trace_diff import diff_traces

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]
GROUNDED = "Customers can request a full refund within 30 days of purchase."
HALLUCINATED = "Customers can request a full refund within 90 days of purchase."


def _client() -> TestClient:
    return TestClient(create_app(seed=False))


def _record(client, agent, content, latency=100, cost=0.001, judge=True,
            extra_step=False):
    trace = client.post(
        "/traces", json={"agent_name": agent, "input": "Refund policy?"}
    ).json()
    client.post(
        f"/traces/{trace['id']}/steps",
        json={"type": "prompt", "content": "Answer from evidence."},
    )
    client.post(
        f"/traces/{trace['id']}/steps",
        json={"type": "output", "content": content,
              "evidence_chunks": EVIDENCE,
              "latency_ms": latency, "cost": cost},
    )
    if extra_step:
        client.post(
            f"/traces/{trace['id']}/steps",
            json={"type": "tool", "content": "lookup_order()",
                  "latency_ms": 50, "cost": 0.0005},
        )
    if judge:
        client.post(f"/traces/{trace['id']}/judge")
    return trace["id"]


def _compare(client, a, b):
    res = client.post(
        "/traces/compare", json={"trace_a_id": a, "trace_b_id": b}
    )
    assert res.status_code == 200, res.text
    return res.json()


def test_diff_shows_fix_latency_and_cost_deltas():
    client = _client()
    bad = _record(client, "agent-v1", HALLUCINATED, latency=300, cost=0.003)
    good = _record(client, "agent-v2", GROUNDED, latency=200, cost=0.002)

    diff = _compare(client, bad, good)
    assert diff["agent_changed"] is True
    assert diff["input_changed"] is False
    assert diff["status_a"] == "flagged" and diff["status_b"] == "passed"
    assert diff["a"]["flagged_claims"] == 1
    assert diff["a"]["failure_types"] == {"unsupported_number": 1}
    assert diff["b"]["flagged_claims"] == 0
    assert diff["deltas"]["flagged_claims"] == -1
    assert diff["deltas"]["total_latency_ms"] == -100
    assert diff["deltas"]["total_cost_usd"] == -0.001
    assert diff["deltas"]["avg_groundedness"] is not None

    prompt, output = diff["steps"]
    assert prompt["change"] == "unchanged"
    assert output["change"] == "changed"
    assert output["content_a"] == HALLUCINATED
    assert output["content_b"] == GROUNDED
    assert output["judge_a"]["passed"] is False
    assert output["judge_a"]["flagged_kinds"] == ["unsupported_number"]
    assert output["judge_b"]["passed"] is True
    assert diff["changed_steps"] == 1


def test_diff_added_and_removed_steps():
    client = _client()
    short = _record(client, "agent", GROUNDED)
    longer = _record(client, "agent", GROUNDED, extra_step=True)

    diff = _compare(client, short, longer)
    assert diff["deltas"]["steps"] == 1
    added = diff["steps"][-1]
    assert added["change"] == "added"
    assert added["type_a"] is None and added["type_b"] == "tool"
    assert added["latency_delta_ms"] == 50

    reverse = _compare(client, longer, short)
    assert reverse["steps"][-1]["change"] == "removed"
    assert reverse["steps"][-1]["latency_delta_ms"] == -50


def test_diff_unjudged_side_has_null_groundedness_delta():
    client = _client()
    judged = _record(client, "agent", GROUNDED)
    unjudged = _record(client, "agent", GROUNDED, judge=False)

    diff = _compare(client, judged, unjudged)
    assert diff["b"]["avg_groundedness"] is None
    assert diff["b"]["judged_output_steps"] == 0
    # Unjudged is not 0.0 grounded, so no delta is invented.
    assert diff["deltas"]["avg_groundedness"] is None
    assert diff["steps"][1]["judge_b"]["passed"] is None


def test_diff_identical_trace_is_all_unchanged():
    client = _client()
    trace_id = _record(client, "agent", GROUNDED)
    diff = _compare(client, trace_id, trace_id)
    assert diff["changed_steps"] == 0
    assert all(s["change"] == "unchanged" for s in diff["steps"])
    assert diff["deltas"]["flagged_claims"] == 0


def test_diff_missing_trace_is_404():
    client = _client()
    trace_id = _record(client, "agent", GROUNDED)
    res = client.post(
        "/traces/compare",
        json={"trace_a_id": trace_id, "trace_b_id": "does-not-exist"},
    )
    assert res.status_code == 404


def test_diff_evidence_change_counts_as_changed():
    a = Trace(agent_name="agent", input="q", steps=[
        Step(trace_id="a", type=StepType.output, content=GROUNDED,
             evidence_chunks=EVIDENCE),
    ])
    b = Trace(agent_name="agent", input="q", steps=[
        Step(trace_id="b", type=StepType.output, content=GROUNDED,
             evidence_chunks=["Different retrieved chunk."]),
    ])
    diff = diff_traces(a, b)
    assert diff["steps"][0]["change"] == "changed"
    assert diff["steps"][0]["evidence_changed"] is True


def test_health_version():
    assert _client().get("/health").json()["version"] == __version__
