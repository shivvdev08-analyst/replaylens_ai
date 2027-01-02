"""Markdown incident report (v1.30.0): human-readable trace export."""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import Step, Trace
from app.report import build_trace_report


def _client():
    return TestClient(create_app(seed=False, api_key=""))


def _flagged_trace(client):
    trace = client.post("/traces", json={
        "agent_name": "support-agent", "input": "Refund window?",
        "tags": ["prod"]}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "Customers can request a refund within 90 days.",
        "evidence_chunks": [
            "Customers can request a refund within 30 days."],
        "latency_ms": 640, "cost": 0.0021})
    client.post(f"/traces/{trace['id']}/judge")
    return trace["id"]


def test_flagged_report_leads_with_verdict_and_claims():
    client = _client()
    tid = _flagged_trace(client)
    res = client.get(f"/traces/{tid}/report")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/markdown")
    assert f"replaylens-trace-{tid}-report.md" in (
        res.headers["content-disposition"])
    body = res.text
    assert "# ReplayLens incident report — support-agent" in body
    assert "FLAGGED — 1 unsupported claim(s)" in body
    assert "| `unsupported_number` |" in body
    assert "90 days" in body and "30 days" in body  # claim + evidence
    assert "640 ms" in body and "$0.0021" in body
    assert "No regression test yet" in body


def test_report_shows_regression_coverage_once_converted():
    client = _client()
    tid = _flagged_trace(client)
    test = client.post(f"/traces/{tid}/regression-test", json={}).json()
    body = client.get(f"/traces/{tid}/report").text
    assert f"`{test['id']}`" in body
    assert "1 flagged claim(s) captured" in body
    assert "No regression test yet" not in body


def test_unjudged_report_claims_no_verdict():
    client = _client()
    trace = client.post("/traces", json={
        "agent_name": "a", "input": "hi"}).json()
    body = client.get(f"/traces/{trace['id']}/report").text
    assert "not judged yet" in body
    assert "(no steps recorded)" in body
    assert "FLAGGED" not in body


def test_passed_report_and_human_feedback():
    client = _client()
    trace = client.post("/traces", json={
        "agent_name": "a", "input": "Refund window?"}).json()
    step = client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "Customers can request a refund within 30 days.",
        "evidence_chunks": [
            "Customers can request a refund within 30 days."]}).json()
    client.post(f"/traces/{trace['id']}/judge")
    client.post(
        f"/traces/{trace['id']}/steps/{step['id']}/feedback",
        json={"verdict": "agree", "note": "checked | manually"})
    body = client.get(f"/traces/{trace['id']}/report").text
    assert "passed — 1 output step(s) judged clean" in body
    assert "Human feedback: agree — checked \\| manually" in body
    assert "## Flagged claims" not in body


def test_step_text_cannot_break_out_of_its_fence():
    trace = Trace(agent_name="a", input="```\n## Forged section")
    trace.steps.append(Step(
        trace_id=trace.id, type="output",
        content="````\n## Also forged"))
    body = build_trace_report(trace, [])
    # Fences are longer than any backtick run inside the content.
    assert "````\n```\n## Forged section\n````" in body
    assert "`````\n````\n## Also forged\n`````" in body


def test_unknown_trace_404_and_version():
    client = _client()
    assert client.get("/traces/nope/report").status_code == 404
    assert client.get("/health").json()["version"] == __version__
