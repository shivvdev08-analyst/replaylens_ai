"""ReplayLens AI Python instrumentation client (single file, stdlib only).

Copy this file into an agent project (or import it from this repo) to record
traces without hand-rolling HTTP calls:

    from replaylens_client import ReplayLensClient

    client = ReplayLensClient()  # REPLAYLENS_URL / REPLAYLENS_API_KEY env
    with client.trace("support-agent", "What is the refund policy?",
                      judge_on_exit=True) as rec:
        rec.prompt("Answer using only the retrieved policy text.")
        with rec.timed_step("retrieval") as step:
            chunks = retrieve(question)          # your code
            step.content = f"Retrieved {len(chunks)} chunk(s)"
            step.evidence_chunks = chunks
        with rec.timed_step("output") as step:
            step.content = answer(question, chunks)   # your code
            step.evidence_chunks = chunks
            step.cost = 0.0021                   # as reported by your agent
    print(rec.trace_id, rec.judged["status"])

Honest scope: this is a thin client over the ReplayLens HTTP API. It records
what your code tells it (latency is measured for timed steps; cost is
whatever you report, never estimated here), and judging happens server-side.
It is not published on PyPI.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

STEP_TYPES = ("prompt", "tool", "retrieval", "output")
DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# Transport: (method, path, payload-or-None, headers) -> (status, parsed JSON)
Transport = Callable[[str, str, Optional[dict], dict], tuple[int, Any]]


class ReplayLensError(RuntimeError):
    """ReplayLens was unreachable or returned an error response."""

    def __init__(self, message: str, status: Optional[int] = None,
                 body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_non_negative(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return float(value)


@dataclass
class TimedStep:
    """Mutable step being filled in inside ``recorder.timed_step(...)``.

    Set ``content`` (required), optionally ``evidence_chunks`` and ``cost``.
    ``latency_ms`` is measured on exit unless set explicitly.
    """
    type: str
    content: str = ""
    evidence_chunks: list = field(default_factory=list)
    cost: float = 0.0
    latency_ms: Optional[float] = None
    recorded: Optional[dict] = None  # server response, set after posting


class TraceRecorder:
    """Records steps onto one already-created trace."""

    def __init__(self, client: "ReplayLensClient", trace: dict):
        self._client = client
        self.trace = trace
        self.trace_id = trace["id"]
        self.judged: Optional[dict] = None

    def step(self, type: str, content: str, evidence_chunks=None,
             latency_ms: float = 0.0, cost: float = 0.0) -> dict:
        if type not in STEP_TYPES:
            raise ValueError(
                f"step type must be one of {STEP_TYPES}, got {type!r}")
        payload = {
            "type": type,
            "content": _require_text("content", content),
            "evidence_chunks": list(evidence_chunks or []),
            "latency_ms": _require_non_negative("latency_ms", latency_ms),
            "cost": _require_non_negative("cost", cost),
        }
        return self._client._request(
            "POST", f"/traces/{self.trace_id}/steps", payload)

    def prompt(self, content: str, **kw) -> dict:
        return self.step("prompt", content, **kw)

    def tool(self, content: str, **kw) -> dict:
        return self.step("tool", content, **kw)

    def retrieval(self, content: str, evidence_chunks=None, **kw) -> dict:
        return self.step("retrieval", content,
                         evidence_chunks=evidence_chunks, **kw)

    def output(self, content: str, evidence_chunks=None, **kw) -> dict:
        return self.step("output", content,
                         evidence_chunks=evidence_chunks, **kw)

    @contextmanager
    def timed_step(self, type: str) -> Iterator[TimedStep]:
        """Time a block of agent work and record it as one step.

        If the block raises and no content was set, the failure itself is
        recorded (``"<type> step failed: <Error>: <message>"``) so the
        trace shows where the run broke; the exception still propagates.
        A recording failure during exception handling never masks the
        original error.
        """
        if type not in STEP_TYPES:
            raise ValueError(
                f"step type must be one of {STEP_TYPES}, got {type!r}")
        step = TimedStep(type=type)
        start = time.perf_counter()
        try:
            yield step
        except BaseException as exc:
            if not step.content.strip():
                step.content = (f"{type} step failed: "
                                f"{exc.__class__.__name__}: {exc}")
            try:
                step.recorded = self._post_timed(step, start)
            except Exception as record_error:  # keep the original error
                exc.add_note(f"ReplayLens recording also failed: "
                             f"{record_error}")
            raise
        step.recorded = self._post_timed(step, start)

    def _post_timed(self, step: TimedStep, start: float) -> dict:
        latency = step.latency_ms
        if latency is None:
            latency = (time.perf_counter() - start) * 1000.0
        return self.step(step.type, step.content,
                         evidence_chunks=step.evidence_chunks,
                         latency_ms=latency, cost=step.cost)

    def judge(self) -> dict:
        self.judged = self._client.judge_trace(self.trace_id)
        return self.judged

    def create_regression_test(self, expected_behavior: Optional[str] = None,
                               judge_criteria: Optional[str] = None) -> dict:
        payload = {}
        if expected_behavior is not None:
            payload["expected_behavior"] = expected_behavior
        if judge_criteria is not None:
            payload["judge_criteria"] = judge_criteria
        return self._client._request(
            "POST", f"/traces/{self.trace_id}/regression-test", payload)

    def export(self) -> dict:
        return self._client._request("GET", f"/traces/{self.trace_id}/export")


class ReplayLensClient:
    """Client for a running ReplayLens server.

    ``base_url`` defaults to ``$REPLAYLENS_URL`` or http://127.0.0.1:8000;
    ``api_key`` defaults to ``$REPLAYLENS_API_KEY`` (pass ``""`` to force
    no key). ``transport`` is injectable for tests.
    """

    def __init__(self, base_url: Optional[str] = None,
                 api_key: Optional[str] = None, timeout: float = 30.0,
                 transport: Optional[Transport] = None):
        base = base_url if base_url is not None else os.environ.get(
            "REPLAYLENS_URL", DEFAULT_BASE_URL)
        self.base_url = base.rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http(s)://, "
                             f"got {base!r}")
        self.api_key = (os.environ.get("REPLAYLENS_API_KEY", "")
                        if api_key is None else api_key)
        self.timeout = timeout
        self._transport = transport or self._urllib_transport

    # -- transport ------------------------------------------------------
    def _urllib_transport(self, method, path, payload, headers):
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers = {**headers, "Content-Type": "application/json"}
        request = urllib.request.Request(
            self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request,
                                        timeout=self.timeout) as response:
                raw = response.read()
                return response.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                body = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                body = raw.decode("utf-8", "replace")
            return error.code, body

    def _request(self, method: str, path: str,
                 payload: Optional[dict] = None) -> Any:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        try:
            status, body = self._transport(method, path, payload, headers)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise ReplayLensError(
                f"Could not reach ReplayLens at {self.base_url} "
                f"({method} {path}): {e}. Is the server running?") from e
        if status >= 400:
            detail = body.get("detail") if isinstance(body, dict) else body
            raise ReplayLensError(
                f"ReplayLens {method} {path} failed with HTTP {status}: "
                f"{detail}", status=status, body=body)
        return body

    # -- API ------------------------------------------------------------
    def health(self) -> dict:
        return self._request("GET", "/health")

    def start_trace(self, agent_name: str, input: str,
                    tags: Optional[list] = None) -> TraceRecorder:
        payload = {
            "agent_name": _require_text("agent_name", agent_name),
            "input": _require_text("input", input),
        }
        if tags:
            payload["tags"] = list(tags)
        trace = self._request("POST", "/traces", payload)
        return TraceRecorder(self, trace)

    @contextmanager
    def trace(self, agent_name: str, input: str,
              judge_on_exit: bool = False,
              tags: Optional[list] = None) -> Iterator[TraceRecorder]:
        """Create a trace, yield its recorder, optionally judge on clean
        exit (never on exception — a crashed run is not judged as if it
        had answered)."""
        recorder = self.start_trace(agent_name, input, tags=tags)
        yield recorder
        if judge_on_exit:
            recorder.judge()

    def get_trace(self, trace_id: str) -> dict:
        return self._request("GET", f"/traces/{trace_id}")

    def judge_trace(self, trace_id: str) -> dict:
        return self._request("POST", f"/traces/{trace_id}/judge", {})

    def list_traces(self, q: Optional[str] = None,
                    agent_name: Optional[str] = None,
                    status: Optional[str] = None,
                    flagged_only: Optional[bool] = None,
                    tag: Optional[str] = None,
                    limit: Optional[int] = None,
                    offset: Optional[int] = None) -> list:
        params = {k: v for k, v in {
            "q": q, "agent_name": agent_name, "status": status,
            "flagged_only": flagged_only, "tag": tag, "limit": limit,
            "offset": offset}.items() if v is not None}
        query = ("?" + urllib.parse.urlencode(params)) if params else ""
        return self._request("GET", f"/traces{query}")

    def metrics(self) -> dict:
        return self._request("GET", "/metrics")
