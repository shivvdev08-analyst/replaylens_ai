"""Trace tags (v1.22.0): label runs (prod, prompt-v2, ...) at creation
or after the fact, filter by exact tag, tags survive persistence,
export/import, and pre-tags databases migrate in place."""
import sqlite3

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import Trace, normalize_tags
from app.store import SqliteStore


def _client(**kwargs):
    kwargs.setdefault("seed", False)
    return TestClient(create_app(**kwargs))


def _trace(client, tags=None, agent="agent-a"):
    body = {"agent_name": agent, "input": "What is the refund policy?"}
    if tags is not None:
        body["tags"] = tags
    res = client.post("/traces", json=body)
    assert res.status_code == 201, res.text
    return res.json()


def test_tags_normalised_lowercase_trimmed_deduped():
    assert normalize_tags([" Prod ", "prod", "Prompt V2", "", "  "]) == [
        "prod", "prompt-v2"]
    client = _client()
    trace = _trace(client, tags=["Prod", " prompt-v2 ", "PROD"])
    assert trace["tags"] == ["prod", "prompt-v2"]
    assert _trace(client)["tags"] == []  # untagged stays untagged


def test_too_many_or_too_long_tags_rejected():
    client = _client()
    res = client.post("/traces", json={
        "agent_name": "a", "input": "q",
        "tags": [f"tag-{i}" for i in range(21)]})
    assert res.status_code == 422
    res = client.post("/traces", json={
        "agent_name": "a", "input": "q", "tags": ["x" * 51]})
    assert res.status_code == 422


def test_tag_filter_is_exact_not_substring():
    client = _client()
    _trace(client, tags=["prod"])
    _trace(client, tags=["production"])
    _trace(client, tags=["staging", "prod"])
    got = client.get("/traces", params={"tag": "PROD"}).json()
    assert len(got) == 2
    assert all("prod" in t["tags"] for t in got)
    assert client.get("/traces", params={"tag": "pro"}).json() == []
    # Free-text search also covers tags.
    assert len(client.get("/traces", params={"q": "staging"}).json()) == 1


def test_retag_existing_trace_and_clear():
    client = _client()
    trace = _trace(client, tags=["prod"])
    res = client.put(f"/traces/{trace['id']}/tags",
                     json={"tags": ["Incident 2026-12", "prod"]})
    assert res.status_code == 200
    assert res.json()["tags"] == ["incident-2026-12", "prod"]
    assert len(client.get(
        "/traces", params={"tag": "incident-2026-12"}).json()) == 1
    res = client.put(f"/traces/{trace['id']}/tags", json={"tags": []})
    assert res.json()["tags"] == []
    assert client.put("/traces/nope/tags",
                      json={"tags": []}).status_code == 404


def test_tags_persist_in_sqlite_and_filter_there(tmp_path):
    db = tmp_path / "tags.db"
    client = _client(db_path=db)
    _trace(client, tags=["prod", "prompt-v2"])
    _trace(client, tags=["production"])
    reopened = _client(db_path=db)
    got = reopened.get("/traces", params={"tag": "prod"}).json()
    assert len(got) == 1 and got[0]["tags"] == ["prod", "prompt-v2"]
    # q matching only a tag must survive SQL candidate narrowing.
    assert len(reopened.get(
        "/traces", params={"q": "prompt-v2"}).json()) == 1


def test_pre_tags_sqlite_database_migrates_in_place(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE traces (id TEXT PRIMARY KEY, agent_name TEXT NOT "
        "NULL, input TEXT NOT NULL, status TEXT NOT NULL, "
        "created_at TEXT NOT NULL)")
    conn.execute(
        "INSERT INTO traces VALUES ('old1','agent-a','q?','completed',"
        "'2026-12-01T00:00:00+00:00')")
    conn.commit()
    conn.close()
    store = SqliteStore(db)
    old = store.get_trace("old1")
    assert old is not None and old.tags == []
    store.add_trace(Trace(agent_name="agent-b", input="q2?",
                          tags=["Prod"]))
    assert [t.agent_name for t in store.search_traces(tag="prod")] == [
        "agent-b"]
    store.close()


def test_tags_travel_with_export_import():
    client = _client()
    trace = _trace(client, tags=["prod", "experiment:rag-2"])
    envelope = client.get(f"/traces/{trace['id']}/export").json()
    imported = client.post("/traces/import", json=envelope)
    assert imported.status_code == 201, imported.text
    assert imported.json()["tags"] == ["prod", "experiment:rag-2"]
    assert imported.json()["id"] != trace["id"]


def test_secret_looking_tag_is_redacted_before_storage():
    client = _client()
    trace = _trace(client, tags=["owner@example.com", "prod"])
    assert trace["tags"] == ["[redacted:email]", "prod"]


def test_health_reports_new_version():
    assert _client().get("/health").json()["version"] == __version__
