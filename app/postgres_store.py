"""PostgreSQL-backed store: same interface as Store/SqliteStore.

Opt-in via REPLAYLENS_DATABASE_URL (see app/main.py); SQLite stays the
zero-dependency default for local runs. Requires the optional ``psycopg``
driver (requirements-postgres.txt) — imported lazily so the default
install never needs it. JSON payloads (evidence chunks, judge results,
flagged claims) live in JSONB columns; timestamps are TIMESTAMPTZ; steps
carry an explicit sequence so replay order is stable, exactly as in the
SQLite store. Search/filter narrows candidates in SQL (ILIKE over trace/step columns
and JSONB text, indexes below) and then verifies exactly with
filter_traces(), so results match the other stores by construction.
"""
from __future__ import annotations

import threading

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
    created_at TIMESTAMPTZ NOT NULL
);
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


def _connect(database_url: str):
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:  # pragma: no cover - exercised via message test
        raise RuntimeError(
            "REPLAYLENS_DATABASE_URL is set but the psycopg driver is not "
            "installed; run: pip install -r requirements-postgres.txt"
        ) from exc
    return psycopg.connect(database_url, row_factory=dict_row)


class PostgresStore:
    """PostgreSQL store behind the same method interface as SqliteStore.

    One connection guarded by a lock, mirroring SqliteStore: correct for
    the single-process MVP; a connection pool is the scaling step, not a
    semantic change.
    """

    name = "postgresql"

    def __init__(self, database_url: str, connect=None) -> None:
        self._lock = threading.Lock()
        self._conn = (connect or _connect)(database_url)
        with self._lock, self._conn.cursor() as cur:
            cur.execute(_SCHEMA)
        self._conn.commit()

    # -- writes ---------------------------------------------------------
    def add_trace(self, trace: Trace) -> Trace:
        with self._lock, self._conn.cursor() as cur:
            self._upsert_trace(cur, trace)
            for seq, step in enumerate(trace.steps):
                self._upsert_step(cur, step, seq)
        self._conn.commit()
        return trace

    def save_trace(self, trace: Trace) -> Trace:
        """Persist mutations (status, judge results) made after creation."""
        return self.add_trace(trace)

    def add_step(self, trace_id: str, step: Step) -> Step | None:
        with self._lock, self._conn.cursor() as cur:
            cur.execute("SELECT 1 FROM traces WHERE id = %s", (trace_id,))
            if cur.fetchone() is None:
                self._conn.rollback()
                return None
            cur.execute(
                "SELECT COUNT(*) AS n FROM steps WHERE trace_id = %s",
                (trace_id,),
            )
            self._upsert_step(cur, step, cur.fetchone()["n"])
        self._conn.commit()
        return step

    def add_regression_test(self, test: RegressionTest) -> RegressionTest:
        from psycopg.types.json import Jsonb

        with self._lock, self._conn.cursor() as cur:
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
        self._conn.commit()
        return test

    def add_regression_run(self, run: RegressionRun) -> RegressionRun:
        from psycopg.types.json import Jsonb

        with self._lock, self._conn.cursor() as cur:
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
        self._conn.commit()
        return run

    def _upsert_trace(self, cur, trace: Trace) -> None:
        cur.execute(
            "INSERT INTO traces VALUES (%s,%s,%s,%s,%s) "
            "ON CONFLICT(id) DO UPDATE SET agent_name=EXCLUDED.agent_name, "
            "input=EXCLUDED.input, status=EXCLUDED.status",
            (trace.id, trace.agent_name, trace.input, trace.status,
             trace.created_at),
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
        with self._lock, self._conn.cursor() as cur:
            cur.execute("SELECT * FROM traces WHERE id = %s", (trace_id,))
            row = cur.fetchone()
            if row is None:
                self._conn.rollback()
                return None
            trace = self._trace_from_row(cur, row)
        self._conn.rollback()  # read-only: end the transaction
        return trace

    def list_traces(self) -> list[Trace]:
        with self._lock, self._conn.cursor() as cur:
            cur.execute("SELECT * FROM traces ORDER BY created_at DESC")
            traces = [self._trace_from_row(cur, r) for r in cur.fetchall()]
        self._conn.rollback()
        return traces

    def search_traces(self, **filters) -> list[Trace]:
        """Newest-first matches: SQL narrows, filter_traces verifies."""
        where, params = build_trace_search_sql("postgres", **filters)
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                f"SELECT * FROM traces{where} ORDER BY created_at DESC",
                params,
            )
            candidates = [self._trace_from_row(cur, r)
                          for r in cur.fetchall()]
        self._conn.rollback()  # read-only: end the transaction
        return filter_traces(candidates, **filters)

    def list_regression_tests(self) -> list[RegressionTest]:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM regression_tests ORDER BY created_at"
            )
            rows = cur.fetchall()
        self._conn.rollback()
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
        with self._lock, self._conn.cursor() as cur:
            cur.execute(query + " ORDER BY created_at", params)
            rows = cur.fetchall()
        self._conn.rollback()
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
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
