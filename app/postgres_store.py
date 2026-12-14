"""PostgreSQL-backed store: same interface as Store/SqliteStore.

Opt-in via REPLAYLENS_DATABASE_URL (see app/main.py); SQLite stays the
zero-dependency default for local runs. Requires the optional ``psycopg``
driver with its pool extra (requirements-postgres.txt) — imported lazily
so the default install never needs it. JSON payloads (evidence chunks,
judge results, flagged claims) live in JSONB columns; timestamps are
TIMESTAMPTZ; steps carry an explicit sequence so replay order is stable,
exactly as in the SQLite store. Search/filter narrows candidates in SQL
(ILIKE over trace/step columns and JSONB text, indexes below) and then
verifies exactly with filter_traces(), so results match the other stores
by construction.

Connections come from a psycopg ConnectionPool (min/max sizes via
REPLAYLENS_PG_POOL_MIN / REPLAYLENS_PG_POOL_MAX, defaults 1/5), so
concurrent requests no longer serialise on one locked connection. Each
operation checks out a connection for one transaction: the pool context
manager commits on success and rolls back on error. Appending a step
takes a per-trace advisory transaction lock before computing the next
sequence, so concurrent appends to the same trace cannot collide on
sequence numbers (the old single-connection lock used to hide that race).
"""
from __future__ import annotations

import os

from .models import (
    JudgeResult,
    RegressionRun,
    RegressionTest,
    Step,
    StepType,
    Trace,
)
from .store import build_trace_search_sql, filter_traces

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    input TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    tags JSONB NOT NULL DEFAULT '[]'::jsonb
);
ALTER TABLE traces ADD COLUMN IF NOT EXISTS tags JSONB NOT NULL
    DEFAULT '[]'::jsonb;
CREATE TABLE IF NOT EXISTS steps (
    id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL REFERENCES traces(id),
    sequence INTEGER NOT NULL,
    type TEXT NOT NULL,
    content TEXT NOT NULL,
    evidence_chunks JSONB NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    cost DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    judge_result JSONB
);
CREATE INDEX IF NOT EXISTS idx_traces_status_created
    ON traces(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_agent_name
    ON traces(agent_name);
CREATE INDEX IF NOT EXISTS idx_steps_trace_sequence
    ON steps(trace_id, sequence);
CREATE TABLE IF NOT EXISTS regression_tests (
    id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    input TEXT NOT NULL,
    expected_behavior TEXT NOT NULL,
    judge_criteria TEXT NOT NULL,
    flagged_claims JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS regression_runs (
    id TEXT PRIMARY KEY,
    regression_test_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    content TEXT NOT NULL,
    evidence_chunks JSONB NOT NULL,
    judge_result JSONB NOT NULL,
    repeated_flagged_claims JSONB NOT NULL,
    passed BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);
"""

DEFAULT_POOL_MIN = 1
DEFAULT_POOL_MAX = 5


def _validate_pool_sizes(min_size: int, max_size: int) -> tuple[int, int]:
    if min_size < 0:
        raise ValueError(
            f"PostgreSQL pool min_size must be >= 0, got {min_size}")
    if max_size < 1:
        raise ValueError(
            f"PostgreSQL pool max_size must be >= 1, got {max_size}")
    if min_size > max_size:
        raise ValueError(
            f"PostgreSQL pool min_size ({min_size}) must not exceed "
            f"max_size ({max_size})")
    return min_size, max_size


def pool_sizes_from_env(env: dict | None = None) -> tuple[int, int]:
    """Pool (min, max) from REPLAYLENS_PG_POOL_MIN/_MAX, defaults 1/5.

    Invalid values fail fast at startup with the variable named, rather
    than silently falling back — a typo'd pool size is an operator error
    worth surfacing.
    """
    env = os.environ if env is None else env
    sizes = []
    for var, default in (("REPLAYLENS_PG_POOL_MIN", DEFAULT_POOL_MIN),
                         ("REPLAYLENS_PG_POOL_MAX", DEFAULT_POOL_MAX)):
        raw = env.get(var)
        if raw is None or raw.strip() == "":
            sizes.append(default)
            continue
        try:
            sizes.append(int(raw))
        except ValueError:
            raise ValueError(
                f"{var} must be an integer, got {raw!r}") from None
    return _validate_pool_sizes(sizes[0], sizes[1])


def _make_pool(database_url: str, min_size: int, max_size: int):
    try:
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
    except ImportError as exc:
        raise RuntimeError(
            "REPLAYLENS_DATABASE_URL is set but the psycopg driver (with "
            "its pool extra) is not installed; run: "
            "pip install -r requirements-postgres.txt"
        ) from exc
    pool = ConnectionPool(
        database_url,
        min_size=min_size,
        max_size=max_size,
        kwargs={"row_factory": dict_row},
        open=True,
    )
    # Fail fast at startup if the database is unreachable, as the old
    # single-connection store did, instead of on the first request.
    pool.wait(timeout=15)
    return pool


class PostgresStore:
    """PostgreSQL store behind the same method interface as SqliteStore.

    Backed by a connection pool: each method runs in its own transaction
    on a checked-out connection, so reads and writes for different
    traces proceed concurrently up to the pool's max size; extra callers
    wait for a free connection instead of failing.
    """

    name = "postgresql"

    def __init__(self, database_url: str, *, pool=None,
                 min_size: int | None = None,
                 max_size: int | None = None) -> None:
        env_min, env_max = pool_sizes_from_env()
        self._min_size, self._max_size = _validate_pool_sizes(
            env_min if min_size is None else min_size,
            env_max if max_size is None else max_size,
        )
        self._pool = pool if pool is not None else _make_pool(
            database_url, self._min_size, self._max_size)
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(_SCHEMA)

    @property
    def pool_info(self) -> dict:
        """Configured pool bounds, surfaced on /health (never credentials)."""
        return {"min_size": self._min_size, "max_size": self._max_size}

    def pool_stats(self) -> dict:
        """Live pool counters from psycopg (size, idle, waiting, ...)."""
        return self._pool.get_stats()

    # -- writes ---------------------------------------------------------
    def add_trace(self, trace: Trace) -> Trace:
        with self._pool.connection() as conn, conn.cursor() as cur:
            self._upsert_trace(cur, trace)
            for seq, step in enumerate(trace.steps):
                self._upsert_step(cur, step, seq)
        return trace

    def save_trace(self, trace: Trace) -> Trace:
        """Persist mutations (status, judge results) made after creation."""
        return self.add_trace(trace)

    def delete_trace(self, trace_id: str) -> dict | None:
        """Delete trace + steps + derived regression tests/runs in one
        transaction; counts returned, None if the trace does not exist."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM traces WHERE id = %s", (trace_id,))
            if cur.fetchone() is None:
                return None
            counts = {}
            for key, table in (("steps", "steps"),
                               ("regression_tests", "regression_tests"),
                               ("regression_runs", "regression_runs")):
                cur.execute(
                    f"DELETE FROM {table} WHERE trace_id = %s", (trace_id,))
                counts[key] = cur.rowcount
            cur.execute("DELETE FROM traces WHERE id = %s", (trace_id,))
        return {"trace_id": trace_id, **counts}

    def add_step(self, trace_id: str, step: Step) -> Step | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM traces WHERE id = %s", (trace_id,))
            if cur.fetchone() is None:
                return None
            # Serialise concurrent appends to this trace (only) so two
            # pooled connections cannot assign the same sequence. The
            # lock is transaction-scoped: released on commit/rollback.
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s))", (trace_id,))
            cur.execute(
                "SELECT COUNT(*) AS n FROM steps WHERE trace_id = %s",
                (trace_id,),
            )
            self._upsert_step(cur, step, cur.fetchone()["n"])
        return step

    def add_regression_test(self, test: RegressionTest) -> RegressionTest:
        from psycopg.types.json import Jsonb

        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO regression_tests VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(id) DO UPDATE SET "
                "expected_behavior=EXCLUDED.expected_behavior, "
                "judge_criteria=EXCLUDED.judge_criteria, "
                "flagged_claims=EXCLUDED.flagged_claims",
                (
                    test.id, test.trace_id, test.agent_name, test.input,
                    test.expected_behavior, test.judge_criteria,
                    Jsonb(test.flagged_claims), test.created_at,
                ),
            )
        return test

    def add_regression_run(self, run: RegressionRun) -> RegressionRun:
        from psycopg.types.json import Jsonb

        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO regression_runs VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(id) DO UPDATE SET passed=EXCLUDED.passed, "
                "judge_result=EXCLUDED.judge_result, "
                "repeated_flagged_claims=EXCLUDED.repeated_flagged_claims",
                (
                    run.id, run.regression_test_id, run.trace_id, run.content,
                    Jsonb(run.evidence_chunks),
                    Jsonb(run.judge_result.model_dump(mode="json")),
                    Jsonb(run.repeated_flagged_claims),
                    run.passed, run.created_at,
                ),
            )
        return run

    def _upsert_trace(self, cur, trace: Trace) -> None:
        from psycopg.types.json import Jsonb

        cur.execute(
            "INSERT INTO traces VALUES (%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT(id) DO UPDATE SET agent_name=EXCLUDED.agent_name, "
            "input=EXCLUDED.input, status=EXCLUDED.status, "
            "tags=EXCLUDED.tags",
            (trace.id, trace.agent_name, trace.input, trace.status,
             trace.created_at, Jsonb(trace.tags)),
        )

    def _upsert_step(self, cur, step: Step, sequence: int) -> None:
        from psycopg.types.json import Jsonb

        cur.execute(
            "INSERT INTO steps VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT(id) DO UPDATE SET sequence=EXCLUDED.sequence, "
            "content=EXCLUDED.content, "
            "evidence_chunks=EXCLUDED.evidence_chunks, "
            "latency_ms=EXCLUDED.latency_ms, cost=EXCLUDED.cost, "
            "judge_result=EXCLUDED.judge_result",
            (
                step.id, step.trace_id, sequence, step.type.value,
                step.content, Jsonb(step.evidence_chunks),
                step.latency_ms, step.cost, step.created_at,
                Jsonb(step.judge_result.model_dump(mode="json"))
                if step.judge_result else None,
            ),
        )

    # -- reads ----------------------------------------------------------
    def get_trace(self, trace_id: str) -> Trace | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM traces WHERE id = %s", (trace_id,))
            row = cur.fetchone()
            if row is None:
                return None
            return self._trace_from_row(cur, row)

    def list_traces(self) -> list[Trace]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM traces ORDER BY created_at DESC")
            return [self._trace_from_row(cur, r) for r in cur.fetchall()]

    def search_traces(self, **filters) -> list[Trace]:
        """Newest-first matches: SQL narrows, filter_traces verifies."""
        where, params = build_trace_search_sql("postgres", **filters)
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT * FROM traces{where} ORDER BY created_at DESC",
                params,
            )
            candidates = [self._trace_from_row(cur, r)
                          for r in cur.fetchall()]
        return filter_traces(candidates, **filters)

    def list_regression_tests(self) -> list[RegressionTest]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM regression_tests ORDER BY created_at"
            )
            rows = cur.fetchall()
        return [
            RegressionTest(
                id=r["id"], trace_id=r["trace_id"],
                agent_name=r["agent_name"], input=r["input"],
                expected_behavior=r["expected_behavior"],
                judge_criteria=r["judge_criteria"],
                flagged_claims=r["flagged_claims"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def get_regression_test(self, test_id: str) -> RegressionTest | None:
        return next(
            (t for t in self.list_regression_tests() if t.id == test_id), None
        )

    def list_regression_runs(
        self, regression_test_id: str | None = None
    ) -> list[RegressionRun]:
        """Runs oldest first, optionally for one regression test."""
        query = "SELECT * FROM regression_runs"
        params: tuple = ()
        if regression_test_id is not None:
            query += " WHERE regression_test_id = %s"
            params = (regression_test_id,)
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(query + " ORDER BY created_at", params)
            rows = cur.fetchall()
        return [
            RegressionRun(
                id=r["id"], regression_test_id=r["regression_test_id"],
                trace_id=r["trace_id"], content=r["content"],
                evidence_chunks=r["evidence_chunks"],
                judge_result=JudgeResult.model_validate(r["judge_result"]),
                repeated_flagged_claims=r["repeated_flagged_claims"],
                passed=r["passed"], created_at=r["created_at"],
            )
            for r in rows
        ]

    def _trace_from_row(self, cur, row: dict) -> Trace:
        cur.execute(
            "SELECT * FROM steps WHERE trace_id = %s ORDER BY sequence",
            (row["id"],),
        )
        steps = [
            Step(
                id=r["id"], trace_id=r["trace_id"], type=StepType(r["type"]),
                content=r["content"], evidence_chunks=r["evidence_chunks"],
                latency_ms=r["latency_ms"], cost=r["cost"],
                created_at=r["created_at"],
                judge_result=(
                    JudgeResult.model_validate(r["judge_result"])
                    if r["judge_result"] else None
                ),
            )
            for r in cur.fetchall()
        ]
        return Trace(
            id=row["id"], agent_name=row["agent_name"], input=row["input"],
            status=row["status"], created_at=row["created_at"], steps=steps,
            tags=row.get("tags") or [],
        )

    def close(self) -> None:
        self._pool.close()
