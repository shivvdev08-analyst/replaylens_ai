from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from .models import (
    JudgeResult,
    RegressionRun,
    RegressionTest,
    Step,
    StepType,
    Trace,
)


def normalize_flag_kind(kind: str | None) -> str | None:
    """Normalise a flag-kind filter: ``"Invented Entity"`` and
    ``"invented-entity"`` both mean the stored kind ``invented_entity``.
    Empty/blank means no filter. Unknown kinds are kept as given (an
    imported trace may carry a custom kind) and simply match nothing
    if no trace has them — never an error."""
    if not kind:
        return None
    normalized = "_".join(kind.strip().lower().replace("-", " ").split())
    return normalized or None


def filter_traces(
    traces: list[Trace],
    q: str | None = None,
    agent_name: str | None = None,
    status: str | None = None,
    flagged_only: bool = False,
    tag: str | None = None,
    flag_kind: str | None = None,
) -> list[Trace]:
    """Apply search/filter criteria to traces, preserving input order.

    ``q`` is a case-insensitive substring matched against the agent name,
    trace input, every step's content and evidence chunks, and flagged
    claim text/reasons — so searching "90 days" finds the trace whose
    judge flagged that claim. ``agent_name`` is a case-insensitive
    substring, ``status`` an exact (case-insensitive) match,
    ``flagged_only`` keeps traces with at least one judged-failed step,
    ``tag`` is an exact match against the trace's normalised tags
    (so tag=prod does not match a trace tagged "production"), and
    ``flag_kind`` keeps traces with at least one flagged claim of
    exactly that kind (e.g. ``invented_entity`` — triage one failure
    signature at a time instead of every flagged trace at once).
    All supplied criteria must match (AND). This function is the exact
    semantic definition: the in-memory store applies it directly, and
    the SQLite/PostgreSQL stores first narrow candidates in SQL (see
    build_trace_search_sql) and then verify with this function, so SQL
    push-down can only change speed, never results.
    """
    needle = q.strip().lower() if q else None
    agent_needle = agent_name.strip().lower() if agent_name else None
    status_needle = status.strip().lower() if status else None
    tag_needle = "-".join(tag.strip().lower().split()) if tag else None
    kind_needle = normalize_flag_kind(flag_kind)

    def matches(trace: Trace) -> bool:
        if agent_needle and agent_needle not in trace.agent_name.lower():
            return False
        if status_needle and trace.status.lower() != status_needle:
            return False
        if tag_needle and tag_needle not in trace.tags:
            return False
        if flagged_only and not any(
            s.judge_result and s.judge_result.passed is False
            for s in trace.steps
        ):
            return False
        if kind_needle and not any(
            s.judge_result
            and any(
                normalize_flag_kind(flag.kind) == kind_needle
                for flag in s.judge_result.flagged_claims
            )
            for s in trace.steps
        ):
            return False
        if needle:
            haystacks = [trace.agent_name, trace.input, *trace.tags]
            for step in trace.steps:
                haystacks.append(step.content)
                haystacks.extend(step.evidence_chunks)
                if step.judge_result:
                    for flag in step.judge_result.flagged_claims:
                        haystacks.extend([flag.claim, flag.reason])
            if not any(needle in h.lower() for h in haystacks):
                return False
        return True

    return [t for t in traces if matches(t)]


def _like_pattern(value: str) -> str:
    """Substring LIKE pattern with %, _ and \\ escaped to literals."""
    escaped = (
        value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )
    return f"%{escaped}%"


def _q_is_sql_safe(q: str) -> bool:
    """True if a q substring survives JSON serialisation unchanged.

    Evidence chunks and judge results are searched as JSON text in SQL.
    A plain printable-ASCII needle without quotes/backslashes appears
    verbatim inside the JSON encoding of any string containing it, so
    the SQL match is a superset of the exact match. Anything else
    (quotes, backslashes, non-ASCII that json.dumps would \\u-escape)
    is left to the exact Python verification pass instead of risking
    a missed candidate.
    """
    return all(32 <= ord(c) < 127 and c not in '"\\' for c in q)


def build_trace_search_sql(
    dialect: str,
    q: str | None = None,
    agent_name: str | None = None,
    status: str | None = None,
    flagged_only: bool = False,
    tag: str | None = None,
    flag_kind: str | None = None,
) -> tuple[str, list]:
    """WHERE clause (possibly empty) + params narrowing trace candidates.

    ``dialect`` is "sqlite" (?) or "postgres" (%s). The clause is a
    superset filter: every trace filter_traces() would keep is kept,
    but JSON-text matches may add false positives (e.g. q matching a
    JSON key), which the caller's exact verification removes. LIKE
    wildcards in user input are escaped, so searching "%" finds a
    literal percent sign, not everything. SQLite case folding uses a
    registered replaylens_lower() Python function (exact str.lower,
    including non-ASCII); PostgreSQL uses ILIKE.
    """
    ph = "?" if dialect == "sqlite" else "%s"

    def like(column: str) -> str:
        if dialect == "sqlite":
            return (
                f"replaylens_lower({column}) LIKE "
                f"replaylens_lower({ph}) ESCAPE '\\'"
            )
        return f"{column} ILIKE {ph} ESCAPE '\\'"

    conditions: list[str] = []
    params: list = []
    if agent_name and agent_name.strip():
        conditions.append(like("traces.agent_name"))
        params.append(_like_pattern(agent_name.strip()))
    if status and status.strip():
        if dialect == "sqlite":
            conditions.append(
                f"replaylens_lower(traces.status) = "
                f"replaylens_lower({ph})"
            )
        else:
            conditions.append(f"lower(traces.status) = lower({ph})")
        params.append(status.strip())
    if tag and tag.strip():
        # Tags are stored as a JSON array; matching the quoted tag text
        # narrows to traces carrying exactly that tag (a substring of a
        # longer tag cannot match because of the surrounding quotes).
        # Exact verification in filter_traces still has the final say.
        normalized = "-".join(tag.strip().lower().split())
        if _q_is_sql_safe(normalized):
            conditions.append(like("traces.tags" if dialect == "sqlite"
                                    else "traces.tags::text"))
            params.append(_like_pattern(f'"{normalized}"'))
    if flagged_only:
        if dialect == "sqlite":
            failed = "json_extract(s.judge_result, '$.passed') = 0"
        else:
            failed = "(s.judge_result ->> 'passed') = 'false'"
        conditions.append(
            "EXISTS (SELECT 1 FROM steps s WHERE s.trace_id = traces.id "
            f"AND s.judge_result IS NOT NULL AND {failed})"
        )
    kind = normalize_flag_kind(flag_kind)
    if kind and _q_is_sql_safe(kind):
        # Flag kinds live inside the judge-result JSON. Matching the
        # quoted kind text narrows candidates; a claim/reason merely
        # mentioning the kind is a false positive the exact
        # filter_traces() verification removes.
        judge_col = ("s.judge_result" if dialect == "sqlite"
                     else "s.judge_result::text")
        conditions.append(
            "EXISTS (SELECT 1 FROM steps s WHERE s.trace_id = traces.id "
            f"AND s.judge_result IS NOT NULL AND {like(judge_col)})"
        )
        params.append(_like_pattern(f'"{kind}"'))
    if q and q.strip() and _q_is_sql_safe(q.strip()):
        pattern = _like_pattern(q.strip())
        if dialect == "sqlite":
            step_cols = ["s.content", "s.evidence_chunks", "s.judge_result"]
        else:
            step_cols = [
                "s.content",
                "s.evidence_chunks::text",
                "s.judge_result::text",
            ]
        step_match = " OR ".join(like(c) for c in step_cols)
        tags_col = "traces.tags" if dialect == "sqlite" else "traces.tags::text"
        conditions.append(
            f"({like('traces.agent_name')} OR {like('traces.input')} OR "
            f"{like(tags_col)} OR "
            "EXISTS (SELECT 1 FROM steps s WHERE s.trace_id = traces.id "
            f"AND ({step_match})))"
        )
        params.extend([pattern] * 6)
    where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
    return where, params


class Store:
    """In-memory store. Fast and dependency-free; data is lost on restart.

    Used by the test suite and when no database path is configured. The API
    only depends on the methods below, so SqliteStore is a drop-in swap.
    """

    name = "in-memory"

    def __init__(self) -> None:
        self._traces: dict[str, Trace] = {}
        self._regression_tests: list[RegressionTest] = []
        self._regression_runs: list[RegressionRun] = []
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

    def search_traces(self, **filters) -> list[Trace]:
        """Newest-first traces matching filter_traces() criteria."""
        return filter_traces(self.list_traces(), **filters)

    def delete_trace(self, trace_id: str) -> dict | None:
        """Delete a trace and everything derived from it (steps live on the
        trace; regression tests/runs copy its input/flagged claims).
        Returns deletion counts, or None if the trace does not exist."""
        with self._lock:
            trace = self._traces.pop(trace_id, None)
            if trace is None:
                return None
            tests = [t for t in self._regression_tests
                     if t.trace_id == trace_id]
            self._regression_tests = [
                t for t in self._regression_tests if t.trace_id != trace_id
            ]
            runs = [r for r in self._regression_runs
                    if r.trace_id == trace_id]
            self._regression_runs = [
                r for r in self._regression_runs if r.trace_id != trace_id
            ]
        return {"trace_id": trace_id, "steps": len(trace.steps),
                "regression_tests": len(tests),
                "regression_runs": len(runs)}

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

    def get_regression_test(self, test_id: str) -> RegressionTest | None:
        return next(
            (t for t in self._regression_tests if t.id == test_id), None
        )

    def add_regression_run(self, run: RegressionRun) -> RegressionRun:
        with self._lock:
            self._regression_runs.append(run)
        return run

    def list_regression_runs(
        self, regression_test_id: str | None = None
    ) -> list[RegressionRun]:
        """Runs oldest first, optionally for one regression test."""
        return [
            r for r in self._regression_runs
            if regression_test_id is None
            or r.regression_test_id == regression_test_id
        ]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    input TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]'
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
CREATE TABLE IF NOT EXISTS regression_runs (
    id TEXT PRIMARY KEY,
    regression_test_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    content TEXT NOT NULL,
    evidence_chunks TEXT NOT NULL,
    judge_result TEXT NOT NULL,
    repeated_flagged_claims TEXT NOT NULL,
    passed INTEGER NOT NULL,
    created_at TEXT NOT NULL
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
    flagged_claims TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class SqliteStore:
    """SQLite-backed store (Python standard library, no extra dependency).

    Traces, steps (with an explicit sequence so replay order is stable),
    judge results, and regression tests survive process restarts. This is
    deliberately SQLite for the local MVP; PostgresStore
    (app/postgres_store.py) implements the same method interface for
    deployments that set REPLAYLENS_DATABASE_URL.
    """

    name = "sqlite"

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # Exact Python str.lower for SQL case folding (SQLite LOWER is
        # ASCII-only); used by build_trace_search_sql.
        self._conn.create_function(
            "replaylens_lower", 1,
            lambda v: v.lower() if isinstance(v, str) else v,
        )
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)
            # Databases created before tags existed have no tags column;
            # CREATE TABLE IF NOT EXISTS cannot add one, so migrate in
            # place (existing traces simply get no tags).
            columns = {r[1] for r in self._conn.execute(
                "PRAGMA table_info(traces)")}
            if "tags" not in columns:
                self._conn.execute(
                    "ALTER TABLE traces ADD COLUMN tags "
                    "TEXT NOT NULL DEFAULT '[]'")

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

    def delete_trace(self, trace_id: str) -> dict | None:
        """Delete trace + steps + derived regression tests/runs in one
        transaction; counts returned, None if the trace does not exist."""
        with self._lock, self._conn:
            exists = self._conn.execute(
                "SELECT 1 FROM traces WHERE id = ?", (trace_id,)
            ).fetchone()
            if exists is None:
                return None
            counts = {}
            for key, table in (("steps", "steps"),
                               ("regression_tests", "regression_tests"),
                               ("regression_runs", "regression_runs")):
                cur = self._conn.execute(
                    f"DELETE FROM {table} WHERE trace_id = ?", (trace_id,)
                )
                counts[key] = cur.rowcount
            self._conn.execute(
                "DELETE FROM traces WHERE id = ?", (trace_id,))
        return {"trace_id": trace_id, **counts}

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
            "INSERT INTO traces VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET agent_name=excluded.agent_name, "
            "input=excluded.input, status=excluded.status, "
            "tags=excluded.tags",
            (trace.id, trace.agent_name, trace.input, trace.status,
             trace.created_at.isoformat(), json.dumps(trace.tags)),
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

    def search_traces(self, **filters) -> list[Trace]:
        """Newest-first matches: SQL narrows, filter_traces verifies."""
        where, params = build_trace_search_sql("sqlite", **filters)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM traces{where} ORDER BY created_at DESC",
                params,
            ).fetchall()
            candidates = [self._trace_from_row(r) for r in rows]
        return filter_traces(candidates, **filters)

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

    def get_regression_test(self, test_id: str) -> RegressionTest | None:
        return next(
            (t for t in self.list_regression_tests() if t.id == test_id), None
        )

    def add_regression_run(self, run: RegressionRun) -> RegressionRun:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO regression_runs "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    run.id, run.regression_test_id, run.trace_id, run.content,
                    json.dumps(run.evidence_chunks),
                    run.judge_result.model_dump_json(),
                    json.dumps(run.repeated_flagged_claims),
                    int(run.passed), run.created_at.isoformat(),
                ),
            )
        return run

    def list_regression_runs(
        self, regression_test_id: str | None = None
    ) -> list[RegressionRun]:
        """Runs oldest first, optionally for one regression test."""
        query = "SELECT * FROM regression_runs"
        params: tuple = ()
        if regression_test_id is not None:
            query += " WHERE regression_test_id = ?"
            params = (regression_test_id,)
        with self._lock:
            rows = self._conn.execute(
                query + " ORDER BY created_at", params
            ).fetchall()
        return [
            RegressionRun(
                id=r["id"], regression_test_id=r["regression_test_id"],
                trace_id=r["trace_id"], content=r["content"],
                evidence_chunks=json.loads(r["evidence_chunks"]),
                judge_result=JudgeResult.model_validate_json(
                    r["judge_result"]
                ),
                repeated_flagged_claims=json.loads(
                    r["repeated_flagged_claims"]
                ),
                passed=bool(r["passed"]), created_at=r["created_at"],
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
            tags=json.loads(row["tags"] or "[]"),
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
