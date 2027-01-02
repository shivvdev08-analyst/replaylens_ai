"""Secret/PII redaction on ingestion (v1.18.0): app/redaction.py.

Traces record prompts/tool calls/evidence verbatim, so ingestion scrubs
recognisable secrets and PII before storage. These tests pin both sides:
real secret shapes are replaced with typed placeholders, and ordinary
agent text (quantities, order ids, policy numbers) is left untouched.
"""
import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.redaction import redact_text, resolve_redaction


def _client(**kwargs):
    return TestClient(create_app(seed=False, **kwargs))


# --- pattern coverage -----------------------------------------------------

@pytest.mark.parametrize("raw,kind", [
    ("key is sk-proj-abcdefghijklmnopqrstuvwxyz0123456789", "api_key"),
    ("use gsk_abcdefghijklmnopqrstuvwxyz012345", "api_key"),
    ("token ghp_abcdefghijklmnopqrstuvwxyz0123456789", "api_key"),
    ("aws AKIAIOSFODNN7EXAMPLE here", "api_key"),
    ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345", "bearer_token"),
    ("password=hunter2secret", "secret_assignment"),
    ("api_key: 'some-plain-value-123'", "secret_assignment"),
    ("mail me at jane.doe+test@example.co.in please", "email"),
    ("call +91 98765 43210 tomorrow", "phone"),
    ("db at postgres://admin:s3cretpass@db.internal:5432/app", "url_password"),
    ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signaturepart", "jwt"),
    ("card 4111 1111 1111 1111 charged", "card_number"),
])
def test_recognisable_secrets_are_redacted(raw, kind):
    scrubbed, counts = redact_text(raw)
    assert f"[redacted:{kind}]" in scrubbed
    assert counts[kind] == 1
    # No recognisable fragment of the secret survives.
    for fragment in ("abcdefghijklmnopqrstuvwxyz", "hunter2", "jane.doe",
                     "98765", "s3cretpass", "4111", "some-plain-value"):
        assert fragment not in scrubbed


def test_private_key_block_redacted_wholly():
    raw = ("-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAsecretbody\n"
           "-----END RSA PRIVATE KEY-----")
    scrubbed, counts = redact_text(raw)
    assert scrubbed == "[redacted:private_key]"
    assert counts == {"private_key": 1}


def test_labels_and_shape_survive():
    scrubbed, _ = redact_text("password=hunter2secret for the staging db")
    assert scrubbed.startswith("password=[redacted:secret_assignment]")


@pytest.mark.parametrize("raw", [
    "Customers can request a refund within 30 days of purchase.",
    "Order 1234567890123 shipped; tracking 9876543210987.",
    "The policy allows 720 hours and a 15 percent restocking fee.",
    "Version 1.18.0 shipped on 2026-12-14 with 191 tests passing.",
    "Card ending 1111 was charged 499 rupees.",  # last-4 only: not a PAN
])
def test_ordinary_text_is_untouched(raw):
    scrubbed, counts = redact_text(raw)
    assert scrubbed == raw
    assert counts == {}


def test_non_luhn_long_number_is_not_a_card():
    scrubbed, counts = redact_text("reference 4111 1111 1111 1112 noted")
    assert "4111" in scrubbed
    assert "card_number" not in counts


# --- configuration --------------------------------------------------------

def test_redaction_on_by_default_and_opt_out():
    assert resolve_redaction({}) is True
    assert resolve_redaction({"REPLAYLENS_REDACTION": "off"}) is False
    assert resolve_redaction({"REPLAYLENS_REDACTION": "ON"}) is True


def test_unrecognised_value_fails_fast():
    with pytest.raises(ValueError, match="REPLAYLENS_REDACTION"):
        resolve_redaction({"REPLAYLENS_REDACTION": "of"})


# --- API behaviour --------------------------------------------------------

def test_health_reports_redaction_and_version():
    body = _client().get("/health").json()
    assert body["version"] == __version__
    assert body["redaction"] == "enabled"
    off = _client(redaction=False).get("/health").json()
    assert off["redaction"] == "disabled"


def test_trace_and_step_ingestion_scrub_before_storage():
    client = _client()
    trace = client.post("/traces", json={
        "agent_name": "support-agent",
        "input": "My key sk-proj-abcdefghijklmnopqrstuvwxyz0123456789 "
                 "fails, email jane@example.com",
    }).json()
    assert "sk-proj" not in trace["input"]
    assert "[redacted:api_key]" in trace["input"]
    assert "[redacted:email]" in trace["input"]

    step = client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "I emailed jane@example.com about the refund.",
        "evidence_chunks": ["Refunds go to the original card; "
                            "contact billing@example.com for help."],
    }).json()
    assert "jane@example.com" not in step["content"]
    assert "billing@example.com" not in step["evidence_chunks"][0]

    # Stored copy (and therefore export/search) is the scrubbed one.
    stored = client.get(f"/traces/{trace['id']}").json()
    assert "jane@example.com" not in str(stored)
    assert client.get("/traces", params={"q": "jane@example.com"}).json() == []


def test_redacted_output_still_judges_against_redacted_evidence():
    client = _client()
    trace = client.post("/traces", json={
        "agent_name": "support-agent", "input": "Where is my refund?",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output",
        "content": "The refund confirmation was sent to jane@example.com.",
        "evidence_chunks": [
            "The refund confirmation is sent to jane@example.com "
            "after approval."],
    })
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    result = judged["steps"][0]["judge_result"]
    # The lowercase placeholder must not trip the invented-entity check.
    assert result["passed"] is True
    assert result["flagged_claims"] == []


def test_import_and_regression_candidate_are_scrubbed():
    client = _client()
    imported = client.post("/traces/import", json={
        "format": "replaylens-trace", "format_version": 1,
        "trace": {
            "agent_name": "imported-agent",
            "input": "password=hunter2secret",
            "status": "flagged",
            "steps": [{
                "type": "output",
                "content": "Answer for jane@example.com within 90 days.",
                "evidence_chunks": ["Refunds within 30 days."],
                "judge_result": {
                    "step_id": "old", "groundedness_score": 0.4,
                    "passed": False, "judge": "rule-based-v5",
                    "flagged_claims": [{
                        "claim": "Answer for jane@example.com within 90 days.",
                        "overlap": 0.4, "reason": "unsupported",
                        "kind": "unsupported_number"}],
                },
            }],
        },
    })
    assert imported.status_code == 201
    assert "hunter2" not in str(imported.json())
    assert "jane@example.com" not in str(imported.json())

    test = client.post(
        f"/traces/{imported.json()['id']}/regression-test").json()
    run = client.post(f"/regression-tests/{test['id']}/run", json={
        "content": "Refunds are issued within 30 days; "
                   "receipt to jane@example.com.",
    }).json()
    assert "jane@example.com" not in run["content"]


def test_redaction_off_stores_verbatim():
    client = _client(redaction=False)
    trace = client.post("/traces", json={
        "agent_name": "local-demo", "input": "email jane@example.com",
    }).json()
    assert trace["input"] == "email jane@example.com"
