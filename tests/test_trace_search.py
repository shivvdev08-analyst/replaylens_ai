import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import Step, Trace
from app.store import SqliteStore

REFUND_EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase."
]


@pytest.fixture()
def client():
    c = TestClient(create_app(seed=False))
    # 1: flagged document-QA trace (90-day claim vs 30-day evidence)
    bad = c.post("/traces", json={
        "agent_name": "document-qa-agent",
        "input": "What is the refund policy?",
    }).json()
    c.post(f"/traces/{bad['id']}/steps", json={
        "type": "output",
        "content": "You can get a full refund within 90 days on every plan.",
        "evidence_chunks": REFUND_EVIDENCE,
    })
    c.post(f"/traces/{bad['id']}/judge")
    # 2: grounded document-QA trace
    good = c.post("/traces", json={
        "agent_name": "document-qa-agent",
        "input": "How long is the refund window?",
    }).json()
    c.post(f"/traces/{good['id']}/steps", json={
        "type": "output",
        "content": "Customers can request a full refund within 30 days of "
                   "purchase.",
        "evidence_chunks": REFUND_EVIDENCE,
    })
    c.post(f"/traces/{good['id']}/judge")
    # 3: unjudged trace from a different agent
    other = c.post("/traces", json={
        "agent_name": "support-bot",
        "input": "Where is my invoice?",
    }).json()
    c.post(f"/traces/{other['id']}/steps", json={
        "type": "output",
        "content": "Your invoice is in the billing portal.",
        "evidence_chunks": ["Invoices live in the billing portal."],
    })
    c.ids = {"bad": bad["id"], "good": good["id"], "other": other["id"]}
    return c


def _ids(response):
    assert response.status_code == 200
    return [t["id"] for t in response.json()]


def test_no_params_returns_all_newest_first(client):
    assert _ids(client.get("/traces")) == [
        client.ids["other"], client.ids["good"], client.ids["bad"],
    ]


def test_q_matches_input_step_evidence_and_flagged_claim(client):
    # input text, case-insensitive
    assert _ids(client.get("/traces", params={"q": "INVOICE"})) == [
        client.ids["other"]
    ]
    # step content only (90-day claim)
    assert _ids(client.get("/traces", params={"q": "90 days"})) == [
        client.ids["bad"]
    ]
    # evidence chunk text shared by both refund traces
    assert set(_ids(client.get("/traces", params={"q": "refund policy:"}))) == {
        client.ids["bad"], client.ids["good"]
    }
    # no match -> empty list, not an error
    assert _ids(client.get("/traces", params={"q": "zzz-no-match"})) == []


def test_agent_status_and_flagged_filters_combine(client):
    assert set(_ids(client.get(
        "/traces", params={"agent_name": "DOCUMENT-QA"}
    ))) == {client.ids["bad"], client.ids["good"]}
    assert _ids(client.get("/traces", params={"status": "flagged"})) == [
        client.ids["bad"]
    ]
    assert _ids(client.get("/traces", params={"status": "passed"})) == [
        client.ids["good"]
    ]
    assert _ids(client.get(
        "/traces", params={"flagged_only": "true"}
    )) == [client.ids["bad"]]
    # AND semantics: flagged + wrong agent matches nothing
    assert _ids(client.get("/traces", params={
        "flagged_only": "true", "agent_name": "support",
    })) == []


def test_pagination_and_validation(client):
    page1 = _ids(client.get("/traces", params={"limit": 2}))
    page2 = _ids(client.get("/traces", params={"limit": 2, "offset": 2}))
    assert len(page1) == 2 and len(page2) == 1
    assert not set(page1) & set(page2)
    assert page1 + page2 == _ids(client.get("/traces"))
    assert client.get("/traces", params={"limit": 0}).status_code == 422
    assert client.get("/traces", params={"limit": 201}).status_code == 422
    assert client.get("/traces", params={"offset": -1}).status_code == 422


def test_sqlite_store_search_matches(tmp_path):
    store = SqliteStore(tmp_path / "search.db")
    trace = Trace(agent_name="document-qa-agent", input="Refund policy?")
    trace.steps.append(Step(
        trace_id=trace.id, type="output",
        content="Refunds take 90 days.",
        evidence_chunks=REFUND_EVIDENCE,
    ))
    store.add_trace(trace)
    store.add_trace(Trace(agent_name="support-bot", input="Invoice?"))

    assert [t.id for t in store.search_traces(q="90 days")] == [trace.id]
    assert [t.agent_name for t in store.search_traces(agent_name="support")] == [
        "support-bot"
    ]
    assert store.search_traces(flagged_only=True) == []  # not judged yet
    store.close()
