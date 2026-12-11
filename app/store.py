from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from .models import JudgeResult, RegressionTest, Step, StepType, Trace


class Store:
    """In-memory store. Fast and dependency-free; data is lost on restart.

    Used by the test suite and when no database path is configured. The API
    only depends on the methods below, so SqliteStore is a drop-in swap.
    """

    def __init__(self) -> None:
        self._traces: dict[str, Trace] = {}
        self._regression_tests: list[RegressionTest] = []
        self._lock = threading.Lock()

    def add_trace(self, trace: Trace) -> Trace:
        with self._lock:
            self._traces[trace.id] = trace
        return trace

    def save_trace(self, trace: Trace) -> Trace:
        """Persist mutations (status, judge results) made after creation."""
        with self._lock:
            self._traces[trace.id] = trace
        return trace

    def get_trace(self, trace_id: str) -> Trace | None:
        return self._traces.get(trace_id)

    def list_traces(self) -> list[Trace]:
        return sorted(
            self._traces.values(), key=lambda t: t.created_at, reverse=True
        )

    def add_step(self, trace_id: str, step: Step) -> Step | None:
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return None
            trace.steps.append(step)
        return step

    def add_regression_test(self, test: RegressionTest) -> RegressionTest:
        with self._lock:
            self._regression_tests.append(test)
        return test

    def list_regression_tests(self) -> list[RegressionTest]:
        return list(self._regression_tests)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    input TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS steps (
    id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL REFERENCES traces(id),
    sequence INTEGER NOT NULL,
    type TEXT NOT NULL,
    content TEXT NOT NULL,
    evidence_chunks TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    cost REAL NOT NULL,
    created_at TEXT NOT NULL,
    judge_result TEXT
);
CREATE TABLE IF NOT EXISTS regression_tests (
    id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    input TEXT NOT NULL,
    expected_behavior TEXT NOT NULL,
    judge_criteria TEXT NOT NULL,
    flagged_claims TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class SqliteStore:
    """SQLite-backed store (Python standard library, no extra dependency).

    Traces, steps (with an explicit sequence so replay order is stable),
    judge results, and regression tests survive process restarts. This is
    deliberately SQLite for the local MVP — not PostgreSQL; the same method
    interface is the seam where a PostgreSQL repository would slot in later.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    # -- writes ---------------------------------------------------------
    def add_trace(self, trace: Trace) -> Trace:
        with self._lock, self._conn:
            self._upsert_trace(trace)
            for seq, step in enumerate(trace.steps):
                self._upsert_step(step, seq)
        return trace

    def save_trace(self, trace: Trace) -> Trace:
        """Persist mutations (status, judge results) made after creation."""
        return self.add_trace(trace)

    def add_step(self, trace_id: str, step: Step) -> Step | None:
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM traces WHERE id = ?", (trace_id,)
            ).fetchone()
            if exists is None:
                return None
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM steps WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
            with self._conn:
                self._upsert_step(step, row["n"])
        return step

    def add_regression_test(self, test: RegressionTest) -> RegressionTest:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO regression_tests VALUES (?,?,?,?,?,?,?,?)",
                (
                    test.id, test.trace_id, test.agent_name, test.input,
                    test.expected_behavior, test.judge_criteria,
                    json.dumps(test.flagged_claims),
                    test.created_at.isoformat(),
                ),
            )
        return test

    def _upsert_trace(self, trace: Trace) -> None:
        self._conn.execute(
            "INSERT INTO traces VALUES (?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET agent_name=excluded.agent_name, "
            "input=excluded.input, status=excluded.status",
            (trace.id, trace.agent_name, trace.input, trace.status,
             trace.created_at.isoformat()),
        )

    def _upsert_step(self, step: Step, sequence: int) -> None:
        self._conn.execute(
            "INSERT INTO steps VALUES (?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET sequence=excluded.sequence, "
            "content=excluded.content, evidence_chunks=excluded.evidence_chunks, "
            "latency_ms=excluded.latency_ms, cost=excluded.cost, "
            "judge_result=excluded.judge_result",
            (
                step.id, step.trace_id, sequence, step.type.value,
                step.content, json.dumps(step.evidence_chunks),
                step.latency_ms, step.cost, step.created_at.isoformat(),
                step.judge_result.model_dump_json() if step.judge_result else None,
            ),
        )

    # -- reads ----------------------------------------------------------
    def get_trace(self, trace_id: str) -> Trace | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM traces WHERE id = ?", (trace_id,)
            ).fetchone()
            if row is None:
                return None
            return self._trace_from_row(row)

    def list_traces(self) -> list[Trace]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC"
            ).fetchall()
            return [self._trace_from_row(r) for r in rows]

    def list_regression_tests(self) -> list[RegressionTest]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM regression_tests ORDER BY created_at"
            ).fetchall()
        return [
            RegressionTest(
                id=r["id"], trace_id=r["trace_id"], agent_name=r["agent_name"],
                input=r["input"], expected_behavior=r["expected_behavior"],
                judge_criteria=r["judge_criteria"],
                flagged_claims=json.loads(r["flagged_claims"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def _trace_from_row(self, row: sqlite3.Row) -> Trace:
        step_rows = self._conn.execute(
            "SELECT * FROM steps WHERE trace_id = ? ORDER BY sequence",
            (row["id"],),
        ).fetchall()
        steps = [
            Step(
                id=r["id"], trace_id=r["trace_id"], type=StepType(r["type"]),
                content=r["content"],
                evidence_chunks=json.loads(r["evidence_chunks"]),
                latency_ms=r["latency_ms"], cost=r["cost"],
                created_at=r["created_at"],
                judge_result=(
                    JudgeResult.model_validate_json(r["judge_result"])
                    if r["judge_result"] else None
                ),
            )
            for r in step_rows
        ]
        return Trace(
            id=row["id"], agent_name=row["agent_name"], input=row["input"],
            status=row["status"], created_at=row["created_at"], steps=steps,
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
