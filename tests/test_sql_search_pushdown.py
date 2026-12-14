"""SQL search push-down must return exactly what filter_traces returns.

The SQLite/PostgreSQL stores narrow candidates in SQL and verify with
filter_traces(); these tests pin the equivalence on the inputs most
likely to break a naive LIKE implementation: LIKE wildcards in the
query, quotes/backslashes/non-ASCII that JSON encoding would escape,
and flagged-claim text that only exists inside the judge-result JSON.
"""
import sqlite3

import pytest

from app.models import FlaggedClaim, JudgeResult, Step, Trace
from app.store import SqliteStore, build_trace_search_sql, filter_traces


def _trace(agent, inp, status="completed", content="", evidence=(),
           judge=None):
    trace = Trace(agent_name=agent, input=inp, status=status)
    step = Step(trace_id=trace.id, type="output", content=content,
                evidence_chunks=list(evidence))
    if judge is not None:
        step.judge_result = JudgeResult(step_id=step.id, **judge)
    trace.steps.append(step)
    return trace


@pytest.fixture()
def store(tmp_path):
    s = SqliteStore(tmp_path / "pushdown.db")
    s.add_trace(_trace(
        "document-qa-agent", "Refund policy?", status="flagged",
        content="Refunds take 90 days, a 100% guarantee.",
        evidence=['Policy says "30 days" only.'],
        judge={"groundedness_score": 0.2, "passed": False,
               "flagged_claims": [FlaggedClaim(
                   claim="Refunds take 90 days", overlap=0.2,
                   reason="number 90 not in evidence",
                   kind="unsupported_number")]},
    ))
    s.add_trace(_trace(
        "document-qa-agent", "Refund window?", status="passed",
        content="Refunds take 30 days.",
        evidence=["Refund policy: 30 days."],
        judge={"groundedness_score": 1.0, "passed": True},
    ))
    s.add_trace(_trace(
        "support_bot", "Where is my invoice?",
        content="See the billing_portal page.",
        evidence=["Invoices live in the billing portal."],
    ))
    s.add_trace(_trace(
        "CAFÉ-agent", "Où est le café?",
        content="Le café est ouvert.",
        evidence=["Café hours: 9 to 5."],
    ))
    yield s
    s.close()


FILTER_CASES = [
    {},
    {"q": "90 days"},
    {"q": "REFUND"},
    {"q": "100%"},               # % is literal, not a wildcard
    {"q": "%"},                  # only the trace containing a percent
    {"q": "billing_portal"},     # _ is literal, not any-char
    {"q": "_"},                  # literal underscore only
    {"q": '"30 days"'},          # quotes: JSON-escaped, Python-verified
    {"q": "café"},               # non-ASCII: Python-verified
    {"q": "CAFÉ"},
    {"q": "number 90 not"},      # flagged-claim reason inside judge JSON
    {"q": "zzz-no-match"},
    {"agent_name": "DOCUMENT-QA"},
    {"agent_name": "support_bot"},
    {"agent_name": "café"},
    {"status": "FLAGGED"},
    {"status": "passed"},
    {"flagged_only": True},
    {"flagged_only": True, "agent_name": "support"},
    {"q": "refund", "status": "passed"},
    {"q": "refund", "flagged_only": True},
]


@pytest.mark.parametrize("filters", FILTER_CASES)
def test_sqlite_search_matches_exact_filter(store, filters):
    expected = [t.id for t in filter_traces(store.list_traces(), **filters)]
    got = [t.id for t in store.search_traces(**filters)]
    assert got == expected


def test_wildcards_do_not_match_everything(store):
    assert len(store.search_traces(q="%")) == 1
    assert len(store.search_traces(q="_")) == 1


def test_search_indexes_exist(tmp_path):
    db = tmp_path / "idx.db"
    SqliteStore(db).close()
    names = {r[0] for r in sqlite3.connect(db).execute(
        "SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"idx_traces_status_created", "idx_traces_agent_name",
            "idx_steps_trace_sequence"} <= names


def test_postgres_sql_builder_escapes_and_placeholders():
    where, params = build_trace_search_sql(
        "postgres", q="100%_x", agent_name="doc_qa",
        status="flagged", flagged_only=True)
    assert where.count("%s") == len(params) == 8  # agent+status+6 q cols (incl. tags)
    assert "ILIKE" in where
    assert "(s.judge_result ->> 'passed') = 'false'" in where
    assert "evidence_chunks::text" in where
    # wildcards escaped to literals in every pattern param
    assert params[0] == "%doc\\_qa%"
    assert all(p == "%100\\%\\_x%" for p in params[2:])


def test_unsafe_q_is_not_pushed_to_sql():
    # Quotes/non-ASCII would be JSON-escaped; the clause must omit q
    # (exact Python verification still applies it) rather than risk
    # missing a candidate.
    for q in ('"30 days"', "café", "back\\slash"):
        where, params = build_trace_search_sql("sqlite", q=q)
        assert where == "" and params == []
    where, params = build_trace_search_sql(
        "sqlite", q="café", status="passed")
    assert "status" in where and params == ["passed"]
