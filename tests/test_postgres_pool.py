"""PostgreSQL connection pooling: config parsing + concurrent use.

Config/fake-pool tests always run (no database needed). The concurrency
tests need a real PostgreSQL and skip unless REPLAYLENS_TEST_DATABASE_URL
points at a throwaway database (same convention as
tests/test_postgres_store.py; they drop the ReplayLens tables first).
"""
import os
import threading
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import Step, Trace
from app.postgres_store import PostgresStore, pool_sizes_from_env

TEST_URL = os.environ.get("REPLAYLENS_TEST_DATABASE_URL")
requires_pg = pytest.mark.skipif(
    not TEST_URL,
    reason="set REPLAYLENS_TEST_DATABASE_URL to run PostgreSQL pool tests",
)


# -- pool size configuration -------------------------------------------

def test_pool_sizes_default_to_1_and_5():
    assert pool_sizes_from_env({}) == (1, 5)


def test_pool_sizes_from_env_override():
    env = {"REPLAYLENS_PG_POOL_MIN": "2", "REPLAYLENS_PG_POOL_MAX": "10"}
    assert pool_sizes_from_env(env) == (2, 10)


def test_pool_sizes_blank_env_uses_defaults():
    env = {"REPLAYLENS_PG_POOL_MIN": " ", "REPLAYLENS_PG_POOL_MAX": ""}
    assert pool_sizes_from_env(env) == (1, 5)


def test_pool_sizes_reject_non_integer_naming_the_variable():
    with pytest.raises(ValueError, match="REPLAYLENS_PG_POOL_MAX"):
        pool_sizes_from_env({"REPLAYLENS_PG_POOL_MAX": "lots"})


@pytest.mark.parametrize("env", [
    {"REPLAYLENS_PG_POOL_MIN": "-1"},
    {"REPLAYLENS_PG_POOL_MAX": "0"},
    {"REPLAYLENS_PG_POOL_MIN": "6", "REPLAYLENS_PG_POOL_MAX": "5"},
])
def test_pool_sizes_reject_impossible_bounds(env):
    with pytest.raises(ValueError):
        pool_sizes_from_env(env)


def test_store_rejects_impossible_sizes_before_connecting():
    # Validation happens before any connection attempt, so a dummy URL
    # is fine here — this must raise ValueError, not a connection error.
    with pytest.raises(ValueError, match="min_size"):
        PostgresStore("postgresql://invalid.invalid/db",
                      min_size=3, max_size=2)


# -- fake pool: checkout/close wiring without a database ----------------

class _FakeCursor:
    def __init__(self, log):
        self._log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self._log.append(sql)


class _FakeConn:
    def __init__(self, log):
        self._log = log

    def cursor(self):
        return _FakeCursor(self._log)


class _FakePool:
    def __init__(self):
        self.executed = []
        self.checkouts = 0
        self.closed = False

    @contextmanager
    def connection(self):
        self.checkouts += 1
        yield _FakeConn(self.executed)

    def get_stats(self):
        return {"pool_size": 1}

    def close(self):
        self.closed = True


def test_store_uses_pool_for_schema_and_close_delegates():
    pool = _FakePool()
    store = PostgresStore("postgresql://unused/db", pool=pool,
                          min_size=1, max_size=4)
    assert pool.checkouts == 1  # schema ran on a checked-out connection
    assert any("CREATE TABLE IF NOT EXISTS traces" in sql
               for sql in pool.executed)
    assert store.pool_info == {"min_size": 1, "max_size": 4}
    assert store.pool_stats() == {"pool_size": 1}
    store.close()
    assert pool.closed is True


# -- real PostgreSQL: concurrency through a small pool ------------------

def _clean_store(min_size=1, max_size=3):
    import psycopg

    with psycopg.connect(TEST_URL) as conn:
        conn.execute(
            "DROP TABLE IF EXISTS regression_runs, regression_tests, "
            "steps, traces CASCADE"
        )
        conn.commit()
    return PostgresStore(TEST_URL, min_size=min_size, max_size=max_size)


@requires_pg
def test_concurrent_step_appends_get_unique_sequences():
    store = _clean_store(max_size=3)
    try:
        trace = store.add_trace(Trace(agent_name="agent", input="q"))
        contents = [f"step {i}" for i in range(12)]
        errors = []

        def append(content):
            try:
                store.add_step(trace.id, Step(
                    trace_id=trace.id, type="output", content=content))
            except Exception as exc:  # collected, asserted below
                errors.append(exc)

        threads = [threading.Thread(target=append, args=(c,))
                   for c in contents]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        fetched = store.get_trace(trace.id)
        # Every append landed exactly once, in sequence order (the
        # advisory lock means no two steps share a sequence slot, so
        # ordering is total even though append order itself races).
        assert sorted(s.content for s in fetched.steps) == sorted(contents)
        assert len(fetched.steps) == 12
        stats = store.pool_stats()
        assert stats["pool_size"] <= 3
    finally:
        store.close()


@requires_pg
def test_concurrent_trace_writes_and_reads_through_pool():
    store = _clean_store(max_size=2)
    try:
        errors = []

        def write(i):
            try:
                store.add_trace(Trace(agent_name=f"agent-{i}", input="q"))
                store.list_traces()
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=write, args=(i,))
                   for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert len(store.list_traces()) == 10
    finally:
        store.close()


@requires_pg
def test_health_reports_pool_bounds_from_env(monkeypatch):
    monkeypatch.setenv("REPLAYLENS_PG_POOL_MIN", "1")
    monkeypatch.setenv("REPLAYLENS_PG_POOL_MAX", "7")
    _clean_store().close()  # drop tables so seed state is deterministic
    app = create_app(seed=False, database_url=TEST_URL)
    try:
        health = TestClient(app).get("/health").json()
        assert health["store"] == "postgresql"
        assert health["pool"] == {"min_size": 1, "max_size": 7}
    finally:
        app.state.store.close()
