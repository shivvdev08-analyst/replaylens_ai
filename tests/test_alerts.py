"""Webhook alerts on flagged traces (v1.21.0): opt-in via
REPLAYLENS_ALERT_WEBHOOK_URL, best-effort delivery, never breaks judging."""
import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.alerts import resolve_alert_config
from app.main import create_app

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]
WEBHOOK = "https://hooks.example.com/services/secret-token"


def _recording_transport(calls, status=200):
    def transport(url, payload, timeout):
        calls.append((url, payload, timeout))
        return status
    return transport


def _client(calls, status=200, **kwargs):
    kwargs.setdefault("alert_webhook_url", WEBHOOK)
    kwargs.setdefault(
        "alert_transport", _recording_transport(calls, status=status))
    return TestClient(create_app(seed=False, **kwargs))


def _add_trace(client, content):
    trace = client.post("/traces", json={
        "agent_name": "agent-a", "input": "What is the refund policy?",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": content, "evidence_chunks": EVIDENCE})
    return trace["id"]


def test_flagged_judging_sends_one_event_with_claims():
    calls = []
    client = _client(calls)
    trace_id = _add_trace(
        client, "Customers can request a full refund within 90 days.")
    res = client.post(f"/traces/{trace_id}/judge")
    assert res.status_code == 200 and res.json()["status"] == "flagged"
    assert len(calls) == 1
    url, payload, timeout = calls[0]
    assert url == WEBHOOK and timeout == 5.0
    assert payload["event"] == "trace_flagged"
    assert payload["trace_id"] == trace_id
    assert payload["agent_name"] == "agent-a"
    assert payload["flagged_claim_count"] == 1
    assert payload["flagged_claims"][0]["kind"] == "unsupported_number"
    assert "90 days" in payload["flagged_claims"][0]["claim"]


def test_passing_trace_sends_nothing():
    calls = []
    client = _client(calls)
    trace_id = _add_trace(
        client,
        "Customers can request a full refund within 30 days of purchase.")
    res = client.post(f"/traces/{trace_id}/judge")
    assert res.json()["status"] == "passed"
    assert calls == []


def test_alerts_disabled_by_default_and_health_never_shows_url():
    calls = []
    client = TestClient(create_app(
        seed=False, alert_webhook_url="",
        alert_transport=_recording_transport(calls)))
    trace_id = _add_trace(
        client, "Customers can request a full refund within 90 days.")
    client.post(f"/traces/{trace_id}/judge")
    assert calls == []
    health = client.get("/health").json()
    assert health["alerts"] == "disabled" and health["version"] == __version__

    enabled = _client([])
    health = enabled.get("/health").json()
    assert health["alerts"] == "webhook"
    assert "secret-token" not in str(health)


def test_webhook_failure_never_breaks_judging():
    def exploding(url, payload, timeout):
        raise ConnectionError("receiver down")

    client = TestClient(create_app(
        seed=False, alert_webhook_url=WEBHOOK, alert_transport=exploding))
    trace_id = _add_trace(
        client, "Customers can request a full refund within 90 days.")
    res = client.post(f"/traces/{trace_id}/judge")
    assert res.status_code == 200 and res.json()["status"] == "flagged"
    # The verdict was persisted before the alert attempt.
    assert client.get(f"/traces/{trace_id}").json()["status"] == "flagged"

    calls = []
    client = _client(calls, status=500)
    trace_id = _add_trace(
        client, "Customers can request a full refund within 90 days.")
    res = client.post(f"/traces/{trace_id}/judge")
    assert res.status_code == 200 and len(calls) == 1


def test_batch_judging_alerts_per_flagged_trace_only():
    calls = []
    client = _client(calls)
    _add_trace(client, "Customers can request a full refund within 90 days.")
    _add_trace(
        client,
        "Customers can request a full refund within 30 days of purchase.")
    res = client.post("/traces/judge-all", json={})
    assert res.json()["flagged"] == 1 and res.json()["passed"] == 1
    assert len(calls) == 1
    assert calls[0][1]["event"] == "trace_flagged"


def test_invalid_config_fails_fast_naming_the_variable():
    assert resolve_alert_config({}, env_file="does-not-exist.env") is None
    with pytest.raises(ValueError, match="REPLAYLENS_ALERT_WEBHOOK_URL"):
        resolve_alert_config(
            {"REPLAYLENS_ALERT_WEBHOOK_URL": "ftp://example.com/hook"},
            env_file="does-not-exist.env")
    with pytest.raises(ValueError, match="REPLAYLENS_ALERT_TIMEOUT_SECONDS"):
        resolve_alert_config(
            {"REPLAYLENS_ALERT_WEBHOOK_URL": WEBHOOK,
             "REPLAYLENS_ALERT_TIMEOUT_SECONDS": "soon"},
            env_file="does-not-exist.env")
    with pytest.raises(ValueError, match="REPLAYLENS_ALERT_TIMEOUT_SECONDS"):
        resolve_alert_config(
            {"REPLAYLENS_ALERT_WEBHOOK_URL": WEBHOOK,
             "REPLAYLENS_ALERT_TIMEOUT_SECONDS": "60"},
            env_file="does-not-exist.env")
    config = resolve_alert_config(
        {"REPLAYLENS_ALERT_WEBHOOK_URL": WEBHOOK,
         "REPLAYLENS_ALERT_TIMEOUT_SECONDS": "2.5"},
        env_file="does-not-exist.env")
    assert config.url == WEBHOOK and config.timeout_seconds == 2.5
