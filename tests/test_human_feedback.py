"""Human feedback on judge verdicts (v1.19.0): agree/disagree labels on
judged steps, agreement rate + disagreement direction in /metrics."""
from fastapi.testclient import TestClient

from app import __version__
from app.feedback import feedback_summary
from app.main import create_app

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]
GROUNDED = "Customers can request a full refund within 30 days of purchase."
INVENTED = "Customers can request a full refund within 90 days of purchase."


def _judged_step(client, content):
    trace = client.post("/traces", json={
        "agent_name": "agent-a", "input": "What is the refund policy?",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": content, "evidence_chunks": EVIDENCE})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    return trace["id"], judged["steps"][0]["id"], judged["steps"][0]


def _client(**kwargs):
    return TestClient(create_app(seed=False, **kwargs))


def test_label_agree_and_disagree_and_metrics_agreement():
    client = _client()
    good_trace, good_step, step = _judged_step(client, GROUNDED)
    bad_trace, bad_step, _ = _judged_step(client, INVENTED)
    assert step["judge_result"]["human_feedback"] is None

    res = client.post(
        f"/traces/{good_trace}/steps/{good_step}/feedback",
        json={"verdict": "agree", "note": "matches policy"})
    assert res.status_code == 200
    fb = res.json()["judge_result"]["human_feedback"]
    assert fb["verdict"] == "agree" and fb["note"] == "matches policy"

    # Disagreeing with a flag = suspected false positive.
    client.post(f"/traces/{bad_trace}/steps/{bad_step}/feedback",
                json={"verdict": "disagree"})
    summary = client.get("/metrics").json()["human_feedback"]
    assert summary == {
        "labelled_steps": 2, "agree": 1, "disagree": 1,
        "agreement_rate": 0.5,
        "disagreed_with_pass": 0, "disagreed_with_flag": 1,
    }


def test_disagree_with_pass_counts_as_suspected_false_negative():
    client = _client()
    trace_id, step_id, _ = _judged_step(client, GROUNDED)
    client.post(f"/traces/{trace_id}/steps/{step_id}/feedback",
                json={"verdict": "disagree", "note": "actually wrong"})
    summary = client.get("/metrics").json()["human_feedback"]
    assert summary["disagreed_with_pass"] == 1
    assert summary["disagreed_with_flag"] == 0
    assert summary["agreement_rate"] == 0.0


def test_agreement_rate_null_until_labelled():
    client = _client()
    _judged_step(client, GROUNDED)
    summary = client.get("/metrics").json()["human_feedback"]
    assert summary["labelled_steps"] == 0
    assert summary["agreement_rate"] is None
    assert feedback_summary([])["agreement_rate"] is None


def test_unjudged_step_and_bad_verdict_rejected():
    client = _client()
    trace = client.post("/traces", json={
        "agent_name": "a", "input": "q"}).json()
    step = client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": GROUNDED,
        "evidence_chunks": EVIDENCE}).json()
    res = client.post(
        f"/traces/{trace['id']}/steps/{step['id']}/feedback",
        json={"verdict": "agree"})
    assert res.status_code == 422  # no verdict to label yet
    client.post(f"/traces/{trace['id']}/judge")
    res = client.post(
        f"/traces/{trace['id']}/steps/{step['id']}/feedback",
        json={"verdict": "shrug"})
    assert res.status_code == 422
    res = client.post("/traces/nope/steps/nope/feedback",
                      json={"verdict": "agree"})
    assert res.status_code == 404
    res = client.post(
        f"/traces/{trace['id']}/steps/nope/feedback",
        json={"verdict": "agree"})
    assert res.status_code == 404


def test_relabel_replaces_and_delete_clears():
    client = _client()
    trace_id, step_id, _ = _judged_step(client, INVENTED)
    url = f"/traces/{trace_id}/steps/{step_id}/feedback"
    client.post(url, json={"verdict": "agree"})
    client.post(url, json={"verdict": "disagree"})
    summary = client.get("/metrics").json()["human_feedback"]
    assert summary["labelled_steps"] == 1 and summary["disagree"] == 1
    res = client.delete(url)
    assert res.json()["judge_result"]["human_feedback"] is None
    assert client.get("/metrics").json()["human_feedback"][
        "labelled_steps"] == 0


def test_rejudging_clears_label_for_old_verdict():
    client = _client()
    trace_id, step_id, _ = _judged_step(client, GROUNDED)
    client.post(f"/traces/{trace_id}/steps/{step_id}/feedback",
                json={"verdict": "agree"})
    rejudged = client.post(f"/traces/{trace_id}/judge").json()
    assert rejudged["steps"][0]["judge_result"]["human_feedback"] is None


def test_feedback_persists_in_sqlite_and_note_is_redacted(tmp_path):
    db = str(tmp_path / "feedback.db")
    client = _client(db_path=db)
    trace_id, step_id, _ = _judged_step(client, INVENTED)
    client.post(f"/traces/{trace_id}/steps/{step_id}/feedback", json={
        "verdict": "disagree",
        "note": "checked by shivv.dev08@gmail.com manually"})
    # Fresh app on the same DB file: label survives the restart, and the
    # email in the note was scrubbed before storage.
    reopened = _client(db_path=db)
    trace = reopened.get(f"/traces/{trace_id}").json()
    fb = trace["steps"][0]["judge_result"]["human_feedback"]
    assert fb["verdict"] == "disagree"
    assert "shivv.dev08@gmail.com" not in fb["note"]
    assert "[redacted:email]" in fb["note"]
    assert reopened.get("/health").json()["version"] == __version__
