"""Flag-kind triage filter (v1.36.0): GET /traces?flag_kind=...

Flagged-only shows every failure at once; triage usually works one
failure signature at a time (all invented entities, then all
unsupported numbers). The filter is an exact kind match, normalised
for case/spacing, pushed into SQL as a candidate-narrowing JSON-text
match and verified exactly, so a claim merely mentioning a kind
string never counts as having that kind.
"""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import FlaggedClaim, JudgeResult, Step, Trace
from app.store import SqliteStore, filter_traces, normalize_flag_kind

EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days "
    "of purchase."
]


def _client():
    c = TestClient(create_app(seed=False))
    ids = {}
    cases = {
        # unsupported_number only (90 vs 30 days)
        "number": "You can get a full refund within 90 days on every plan.",
        # invented_entity only (AcmePay is not in the evidence)
        "entity": "Refunds are processed through AcmePay. Customers can "
                  "request a full refund within 30 days of purchase.",
        # grounded: passes, no flags
        "good": "Customers can request a full refund within 30 days of "
                "purchase.",
    }
    for name, content in cases.items():
        trace = c.post("/traces", json={
            "agent_name": "document-qa-agent",
            "input": "What is the refund policy?",
        }).json()
        c.post(f"/traces/{trace['id']}/steps", json={
            "type": "output", "content": content,
            "evidence_chunks": EVIDENCE,
        })
        c.post(f"/traces/{trace['id']}/judge")
        ids[name] = trace["id"]
    # unjudged trace: no verdict, must never match a kind filter
    other = c.post("/traces", json={
        "agent_name": "support-bot", "input": "Where is my invoice?",
    }).json()
    ids["unjudged"] = other["id"]
    return c, ids


def _ids(response):
    assert response.status_code == 200
    return [t["id"] for t in response.json()]


def test_flag_kind_matches_exactly_one_failure_signature():
    c, ids = _client()
    assert _ids(c.get("/traces", params={
        "flag_kind": "unsupported_number"})) == [ids["number"]]
    assert _ids(c.get("/traces", params={
        "flag_kind": "invented_entity"})) == [ids["entity"]]
    # grounded and unjudged traces match no kind
    assert _ids(c.get("/traces", params={
        "flag_kind": "missing_evidence"})) == []


def test_flag_kind_is_case_and_spacing_insensitive():
    c, ids = _client()
    for spelling in ("Invented Entity", "invented-entity",
                     "INVENTED_ENTITY", " invented_entity "):
        assert _ids(c.get("/traces", params={"flag_kind": spelling})) == [
            ids["entity"]], spelling
    assert normalize_flag_kind("") is None
    assert normalize_flag_kind("  ") is None
    assert normalize_flag_kind(None) is None


def test_unknown_kind_is_empty_not_an_error():
    c, _ = _client()
    # An imported trace could carry a custom kind, so unknown kinds
    # are a valid filter that simply matches nothing here.
    assert _ids(c.get("/traces", params={"flag_kind": "made_up_kind"})) == []


def test_flag_kind_combines_with_other_filters_as_and():
    c, ids = _client()
    assert _ids(c.get("/traces", params={
        "flag_kind": "invented_entity",
        "agent_name": "document-qa"})) == [ids["entity"]]
    assert _ids(c.get("/traces", params={
        "flag_kind": "invented_entity",
        "agent_name": "support-bot"})) == []
    assert _ids(c.get("/traces", params={
        "flag_kind": "unsupported_number", "q": "90 days"})) == [
        ids["number"]]
    assert _ids(c.get("/traces", params={
        "flag_kind": "unsupported_number", "status": "passed"})) == []


def _trace_with_flag(kind, claim):
    trace = Trace(agent_name="agent", input="q?", status="flagged")
    step = Step(trace_id=trace.id, type="output", content=claim)
    step.judge_result = JudgeResult(
        step_id=step.id, groundedness_score=0.2, passed=False,
        flagged_claims=[FlaggedClaim(
            claim=claim, overlap=0.2, reason="test flag", kind=kind)],
    )
    trace.steps = [step]
    return trace


def test_mentioning_a_kind_string_is_not_having_that_kind(tmp_path):
    # The SQL push-down matches the quoted kind inside judge-result
    # JSON, so this claim text is a deliberate false positive for
    # flag_kind=invented_entity; exact verification must remove it in
    # the SQLite store just as filter_traces does in memory.
    mention = _trace_with_flag(
        "low_overlap", 'The log said "invented_entity" yesterday.')
    real = _trace_with_flag("invented_entity", "Paid via AcmePay.")
    custom = _trace_with_flag("custom_kind", "Something odd happened.")
    traces = [mention, real, custom]
    assert [t.id for t in filter_traces(
        traces, flag_kind="invented_entity")] == [real.id]
    assert [t.id for t in filter_traces(
        traces, flag_kind="custom_kind")] == [custom.id]

    store = SqliteStore(tmp_path / "kinds.db")
    for trace in traces:
        store.add_trace(trace)
    assert [t.id for t in store.search_traces(
        flag_kind="invented_entity")] == [real.id]
    assert [t.id for t in store.search_traces(
        flag_kind="low_overlap")] == [mention.id]
    store.close()


def test_health_reports_new_version():
    c, _ = _client()
    assert c.get("/health").json()["version"] == __version__
