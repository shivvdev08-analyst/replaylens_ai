"""Judge disagreement queue (v1.36.0): the review list behind the
agreement rate — steps where a human overruled the judge, split into
suspected false positives / false negatives."""
from fastapi.testclient import TestClient

from app import __version__
from app.feedback import disagreement_queue
from app.main import create_app

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]
GROUNDED = "Customers can request a full refund within 30 days of purchase."
INVENTED = "Customers can request a full refund within 90 days of purchase."


def _client():
    return TestClient(create_app(seed=False))


def _labelled(client, content, verdict, note="", agent="agent-a",
              tags=None):
    trace = client.post("/traces", json={
        "agent_name": agent, "input": "What is the refund policy?",
        "tags": tags or [],
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": content, "evidence_chunks": EVIDENCE})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    step_id = judged["steps"][0]["id"]
    client.post(f"/traces/{trace['id']}/steps/{step_id}/feedback",
                json={"verdict": verdict, "note": note})
    return trace["id"], step_id


def test_queue_lists_overruled_verdicts_by_direction():
    client = _client()
    # Human overrules a flag -> suspected false positive.
    fp_trace, _ = _labelled(client, INVENTED, "disagree",
                            note="90 days is the new policy")
    # Human overrules a pass -> suspected false negative.
    fn_trace, _ = _labelled(client, GROUNDED, "disagree",
                            note="policy changed, answer stale")
    # Agree labels never enter the queue.
    _labelled(client, GROUNDED, "agree")

    body = client.get("/judge/disagreements").json()
    assert body["labelled_steps"] == 3
    assert body["agreement_rate"] == round(1 / 3, 3)
    assert body["disagreements"] == 2
    assert body["suspected_false_positives"] == 1
    assert body["suspected_false_negatives"] == 1
    by_trace = {i["trace_id"]: i for i in body["items"]}
    fp = by_trace[fp_trace]
    assert fp["direction"] == "suspected_false_positive"
    assert fp["judge_passed"] is False
    assert fp["human_note"] == "90 days is the new policy"
    assert fp["answer"] == INVENTED
    assert fp["evidence_chunks"] == EVIDENCE
    assert fp["flagged_claims"][0]["kind"] == "unsupported_number"
    fn = by_trace[fn_trace]
    assert fn["direction"] == "suspected_false_negative"
    assert fn["judge_passed"] is True
    assert fn["flagged_claims"] == []


def test_direction_agent_tag_filters_and_limit():
    client = _client()
    _labelled(client, INVENTED, "disagree", agent="agent-a",
              tags=["Prod"])
    _labelled(client, GROUNDED, "disagree", agent="agent-b",
              tags=["staging"])

    only_fn = client.get(
        "/judge/disagreements",
        params={"direction": "suspected_false_negative"}).json()
    assert only_fn["disagreements"] == 1
    assert only_fn["items"][0]["agent_name"] == "agent-b"
    assert only_fn["suspected_false_positives"] == 0

    by_agent = client.get("/judge/disagreements",
                          params={"agent_name": "AGENT-A"}).json()
    assert [i["agent_name"] for i in by_agent["items"]] == ["agent-a"]

    # Tag filter is exact after normalisation, like GET /traces?tag=.
    by_tag = client.get("/judge/disagreements",
                        params={"tag": " prod "}).json()
    assert by_tag["disagreements"] == 1
    assert client.get("/judge/disagreements",
                      params={"tag": "pro"}).json()["disagreements"] == 0

    limited = client.get("/judge/disagreements",
                         params={"limit": 1}).json()
    assert limited["disagreements"] == 2  # counts are pre-limit
    assert len(limited["items"]) == 1

    assert client.get("/judge/disagreements",
                      params={"direction": "false_positive"}
                      ).status_code == 422
    assert client.get("/judge/disagreements",
                      params={"limit": 0}).status_code == 422


def test_empty_queue_and_null_agreement_rate():
    client = _client()
    body = client.get("/judge/disagreements").json()
    assert body["items"] == []
    assert body["disagreements"] == 0
    assert body["labelled_steps"] == 0
    assert body["agreement_rate"] is None
    assert disagreement_queue([])["agreement_rate"] is None


def test_newest_label_first_and_cleared_label_leaves_queue():
    client = _client()
    first, _ = _labelled(client, INVENTED, "disagree", note="first")
    second, second_step = _labelled(client, GROUNDED, "disagree",
                                    note="second")
    items = client.get("/judge/disagreements").json()["items"]
    assert [i["trace_id"] for i in items] == [second, first]

    client.delete(f"/traces/{second}/steps/{second_step}/feedback")
    body = client.get("/judge/disagreements").json()
    assert [i["trace_id"] for i in body["items"]] == [first]
    assert body["labelled_steps"] == 1


def test_health_version():
    client = _client()
    assert client.get("/health").json()["version"] == __version__
