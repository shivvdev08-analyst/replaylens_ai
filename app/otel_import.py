"""OpenTelemetry (OTLP/JSON) import: external agent spans -> traces.

Export (app/otel_export.py) sends a ReplayLens run out to a tracing
backend; this is the reverse direction. Teams that already instrument
their agent with OpenTelemetry GenAI semantic conventions can POST the
OTLP/JSON ``ExportTraceServiceRequest`` payload their Collector would
receive to ``POST /otel/import`` and get replayable, judgeable
ReplayLens traces back -- no ReplayLens SDK in the agent required.

Mapping, and its honest limits:

- Spans are grouped by ``traceId`` (one ReplayLens trace per OTel
  trace, across resources/scopes), ordered by start time. The root
  span (no parent in the payload) supplies agent/input/tags and is
  not itself a step when it has children; a lone span becomes a
  one-step trace. Step type comes from ``replaylens.step.type`` when
  present (our own export round-trips), else
  ``gen_ai.operation.name`` (chat -> output, execute_tool -> tool,
  retrieval/embeddings -> retrieval), else span-name heuristics.
- Content comes from ``replaylens.step.content``, GenAI
  input/output message attributes (JSON strings or already-decoded
  lists), tool call/result attributes, or the span name. Latency is
  the span duration; cost only from an explicit cost attribute --
  token counts alone never become an invented dollar figure.
- An output step with no evidence of its own inherits the preceding
  retrieval steps' content as evidence chunks, because that is what
  the judge needs and where a RAG trace actually recorded it.
- Judge verdicts are reconstructed only from ``replaylens.judge.*``
  attributes/flagged-claim events (our export); a generic ERROR span
  makes the trace status ``error``, never an invented judge verdict.
- Idempotency: each imported trace is tagged
  ``otel-trace-<traceId>``; re-importing the same payload (a Collector
  retry) is reported as skipped instead of duplicating traces.
  Removing that tag removes the dedupe key.
- This is JSON import of the OTLP payload shape, not an OTLP
  receiver: no protobuf/gRPC endpoint, no streaming. Payloads are
  capped and validated whole -- a malformed span rejects the import
  with nothing stored, rather than importing half a trace.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from .models import FlaggedClaim, JudgeResult, Step, StepType, Trace

MAX_SPANS = 1000
MAX_TRACES = 100
MAX_CONTENT_CHARS = 20000
MAX_EVIDENCE_CHUNKS = 100

_TRACE_ID = re.compile(r"^[0-9a-fA-F]{32}$")
_SPAN_ID = re.compile(r"^[0-9a-fA-F]{16}$")

_OPERATION_TYPES = {
    "chat": StepType.output,
    "text_completion": StepType.output,
    "generate_content": StepType.output,
    "execute_tool": StepType.tool,
    "retrieval": StepType.retrieval,
    "embeddings": StepType.retrieval,
    "invoke_agent": StepType.tool,
    "create_agent": StepType.tool,
}


def _attr_value(value) -> object:
    """Decode one OTLP/JSON AnyValue into a Python value."""
    if not isinstance(value, dict):
        return value
    if "stringValue" in value:
        return value["stringValue"]
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "intValue" in value:
        try:
            return int(value["intValue"])
        except (TypeError, ValueError):
            return value["intValue"]
    if "doubleValue" in value:
        try:
            return float(value["doubleValue"])
        except (TypeError, ValueError):
            return value["doubleValue"]
    if "arrayValue" in value:
        values = (value["arrayValue"] or {}).get("values") or []
        return [_attr_value(v) for v in values]
    if "kvlistValue" in value:
        return _attrs((value["kvlistValue"] or {}).get("values"))
    return None


def _attrs(raw) -> dict:
    out = {}
    for attr in raw or []:
        if isinstance(attr, dict) and attr.get("key"):
            out[str(attr["key"])] = _attr_value(attr.get("value"))
    return out


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, default=str)


def _message_texts(value) -> list[tuple[str, str]]:
    """(role, text) pairs from a GenAI messages attribute.

    Accepts the JSON-string form the semconv specifies and the
    already-decoded list some exporters emit; parts may carry the
    text under ``content`` or ``text``.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return [("", value.strip())] if value.strip() else []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    out = []
    for message in value:
        if isinstance(message, str):
            if message.strip():
                out.append(("", message.strip()))
            continue
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        parts = message.get("parts")
        if parts is None:
            parts = message.get("content")
        texts = []
        if isinstance(parts, str):
            texts.append(parts)
        elif isinstance(parts, list):
            for part in parts:
                if isinstance(part, str):
                    texts.append(part)
                elif isinstance(part, dict):
                    text = part.get("content") or part.get("text")
                    if isinstance(text, str) and text.strip():
                        texts.append(text)
        joined = "\n".join(t.strip() for t in texts if t.strip())
        if joined:
            out.append((role, joined))
    return out


def _first_text(attrs: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        text = _text(attrs.get(key))
        if text:
            return text
    return ""


def _input_text(attrs: dict) -> str:
    text = _first_text(attrs, (
        "replaylens.trace.input", "gen_ai.prompt", "input.value",
        "llm.prompt", "gen_ai.input",
    ))
    if text:
        return text
    messages = _message_texts(attrs.get("gen_ai.input.messages"))
    if not messages:
        messages = _message_texts(attrs.get("gen_ai.prompt.messages"))
    users = [t for role, t in messages if role == "user"]
    if users:
        return users[-1]
    return "\n".join(t for _, t in messages)


def _output_text(attrs: dict) -> str:
    text = _first_text(attrs, (
        "gen_ai.completion", "output.value", "llm.completion",
        "gen_ai.output", "gen_ai.tool.call.result", "tool.output",
    ))
    if text:
        return text
    messages = _message_texts(attrs.get("gen_ai.output.messages"))
    assistants = [t for role, t in messages
                  if role in ("assistant", "model", "")]
    return "\n".join(assistants or [t for _, t in messages])


def _evidence(attrs: dict) -> list[str]:
    raw = attrs.get("replaylens.step.evidence")
    if raw is None:
        raw = attrs.get("gen_ai.retrieval.documents")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = [raw]
    chunks = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict):
            text = _text(item.get("content") or item.get("text")
                         or item.get("document"))
        else:
            text = _text(item)
        if text:
            chunks.append(text[:MAX_CONTENT_CHARS])
    return chunks[:MAX_EVIDENCE_CHUNKS]


def _step_type(span: dict, attrs: dict) -> StepType:
    declared = _text(attrs.get("replaylens.step.type")).lower()
    if declared in StepType.__members__:
        return StepType(declared)
    operation = _text(attrs.get("gen_ai.operation.name")).lower()
    if operation in _OPERATION_TYPES:
        return _OPERATION_TYPES[operation]
    name = str(span.get("name") or "").lower()
    if any(w in name for w in ("retriev", "search", "embedding")):
        return StepType.retrieval
    if "prompt" in name:
        return StepType.prompt
    if any(w in name for w in ("tool", "function")):
        return StepType.tool
    if any(w in name for w in ("chat", "completion", "generate",
                               "output", "answer")):
        return StepType.output
    return StepType.tool


def _span_content(span: dict, attrs: dict, step_type: StepType) -> str:
    content = _first_text(attrs, ("replaylens.step.content",))
    if not content and step_type == StepType.output:
        content = _output_text(attrs)
    if not content and step_type == StepType.prompt:
        content = _input_text(attrs)
    if not content and step_type == StepType.tool:
        tool = _first_text(attrs, ("gen_ai.tool.name", "tool.name"))
        args = _first_text(attrs, (
            "gen_ai.tool.call.arguments", "tool.input", "input.value"))
        result = _first_text(attrs, (
            "gen_ai.tool.call.result", "tool.output", "output.value"))
        pieces = [p for p in (
            f"{tool}({args})" if tool and args else tool or args,
            f"-> {result}" if result else "",
        ) if p]
        content = " ".join(pieces)
    if not content:
        content = _output_text(attrs) or _input_text(attrs)
    if not content:
        content = str(span.get("name") or "span").strip() or "span"
    status = span.get("status") or {}
    # Our own export marks judge-flagged steps ERROR; that verdict is
    # reconstructed as a judge result, not glued onto the content.
    if status.get("code") == 2 and not isinstance(
            attrs.get("replaylens.judge.passed"), bool):
        message = _text(status.get("message")) or _first_text(
            attrs, ("error.type", "exception.type"))
        if message and message not in content:
            content = f"{content} [error: {message}]"
    return content[:MAX_CONTENT_CHARS]


def _cost(attrs: dict) -> float:
    for key in ("replaylens.step.cost_usd", "gen_ai.usage.cost",
                "llm.usage.total_cost", "gen_ai.cost_usd"):
        value = attrs.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, float(value))
    return 0.0


def _judge_result(span: dict, attrs: dict, step_id: str):
    """Reconstruct a verdict only from our own export's attributes."""
    passed = attrs.get("replaylens.judge.passed")
    if not isinstance(passed, bool):
        return None

    def score(name):
        value = attrs.get(f"replaylens.judge.{name}_score")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return min(1.0, max(0.0, float(value)))
        return None

    claims = []
    for event in span.get("events") or []:
        if not isinstance(event, dict) \
                or event.get("name") != "replaylens.flagged_claim":
            continue
        event_attrs = _attrs(event.get("attributes"))
        overlap = event_attrs.get("replaylens.flagged_claim.overlap")
        claims.append(FlaggedClaim(
            claim=_text(event_attrs.get(
                "replaylens.flagged_claim.claim")) or "(flagged claim)",
            overlap=(float(overlap) if isinstance(overlap, (int, float))
                     else 0.0),
            reason=_text(event_attrs.get(
                "replaylens.flagged_claim.reason")),
            kind=_text(event_attrs.get(
                "replaylens.flagged_claim.kind")) or "llm_flagged",
        ))
    return JudgeResult(
        step_id=step_id,
        groundedness_score=score("groundedness"),
        relevance_score=score("relevance"),
        instruction_following_score=score("instruction_following"),
        flagged_claims=claims,
        passed=passed,
        judge=_text(attrs.get("replaylens.judge.name")) or "otel-import",
    )


def _parse_spans(payload) -> list[dict]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be an OTLP/JSON object")
    resource_spans = payload.get("resourceSpans")
    if not isinstance(resource_spans, list) or not resource_spans:
        raise ValueError(
            "payload must carry a non-empty resourceSpans list "
            "(OTLP/JSON ExportTraceServiceRequest shape)")
    spans = []
    for resource_span in resource_spans:
        if not isinstance(resource_span, dict):
            raise ValueError("each resourceSpans entry must be an object")
        resource_attrs = _attrs(
            (resource_span.get("resource") or {}).get("attributes"))
        scopes = resource_span.get("scopeSpans") \
            or resource_span.get("instrumentationLibrarySpans") or []
        if not isinstance(scopes, list):
            raise ValueError("scopeSpans must be a list")
        for scope in scopes:
            if not isinstance(scope, dict):
                raise ValueError("each scopeSpans entry must be an object")
            for span in scope.get("spans") or []:
                if not isinstance(span, dict):
                    raise ValueError("each span must be an object")
                spans.append({**span, "_resource_attrs": resource_attrs})
    if not spans:
        raise ValueError("payload contains no spans")
    if len(spans) > MAX_SPANS:
        raise ValueError(
            f"payload has {len(spans)} spans; at most {MAX_SPANS} "
            "per import")
    return spans


def _validate_span(span: dict, index: int) -> tuple[str, str, int, int]:
    trace_id = str(span.get("traceId") or "").lower()
    span_id = str(span.get("spanId") or "").lower()
    if not _TRACE_ID.match(trace_id) or set(trace_id) == {"0"}:
        raise ValueError(
            f"span {index}: traceId must be 32 non-zero hex chars")
    if not _SPAN_ID.match(span_id) or set(span_id) == {"0"}:
        raise ValueError(
            f"span {index}: spanId must be 16 non-zero hex chars")
    try:
        start = int(span.get("startTimeUnixNano"))
        end = int(span.get("endTimeUnixNano", start))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"span {index}: start/endTimeUnixNano must be integers"
        ) from exc
    if start < 0 or end < start:
        raise ValueError(
            f"span {index}: endTimeUnixNano is before startTimeUnixNano")
    return trace_id, span_id, start, end


def _moment(nanos: int) -> datetime:
    return datetime.fromtimestamp(nanos / 1_000_000_000,
                                  tz=timezone.utc)


def parse_otlp_import(payload) -> list[Trace]:
    """Validate an OTLP/JSON payload and build (unstored) traces.

    Raises ValueError with the offending span named; the caller stores
    nothing when it raises, so a bad payload never half-imports.
    """
    spans = _parse_spans(payload)
    groups: dict[str, list[dict]] = {}
    for index, span in enumerate(spans):
        trace_id, span_id, start, end = _validate_span(span, index)
        span["_trace_id"], span["_span_id"] = trace_id, span_id
        span["_start"], span["_end"] = start, end
        span["_attrs"] = _attrs(span.get("attributes"))
        groups.setdefault(trace_id, []).append(span)
    if len(groups) > MAX_TRACES:
        raise ValueError(
            f"payload has {len(groups)} traces; at most {MAX_TRACES} "
            "per import")

    traces = []
    for trace_id, group in groups.items():
        ids = [s["_span_id"] for s in group]
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"trace {trace_id}: duplicate spanId in payload")
        group.sort(key=lambda s: (s["_start"], s["_span_id"]))
        id_set = set(ids)
        roots = [s for s in group
                 if str(s.get("parentSpanId") or "").lower()
                 not in id_set]
        root = roots[0] if roots else group[0]
        # The root describes the run; it is a step only when it is
        # the whole trace (e.g. a lone chat span).
        step_spans = group if len(group) == 1 else [
            s for s in group if s is not root]

        agent = ""
        for span in [root, *group]:
            agent = _first_text(span["_attrs"], ("gen_ai.agent.name",))
            if agent:
                break
        if not agent:
            service = _text(root["_resource_attrs"].get("service.name"))
            agent = service if service and not service.startswith(
                "unknown_service") else "otel-import"

        trace_input = _input_text(root["_attrs"])
        if not trace_input:
            for span in group:
                trace_input = _input_text(span["_attrs"])
                if trace_input:
                    break
        if not trace_input:
            trace_input = str(root.get("name") or "OTel trace").strip()

        tags = root["_attrs"].get("replaylens.trace.tags")
        tag_list = [_text(t) for t in tags] if isinstance(tags, list) \
            else []
        tag_list += ["otel-import", f"otel-trace-{trace_id}"]

        trace = Trace(
            agent_name=agent[:200],
            input=trace_input[:MAX_CONTENT_CHARS] or "OTel trace",
            status="completed",
            tags=tag_list,
            created_at=_moment(root["_start"]),
        )
        retrieval_evidence: list[str] = []
        for span in step_spans:
            attrs = span["_attrs"]
            step_type = _step_type(span, attrs)
            evidence = _evidence(attrs)
            if step_type == StepType.retrieval:
                retrieval_evidence.extend(
                    evidence or [_span_content(span, attrs, step_type)])
            elif step_type == StepType.output and not evidence:
                # The judge checks the answer against retrieved
                # evidence; a RAG trace recorded it on the retrieval
                # span, so carry it onto the output step.
                evidence = retrieval_evidence[-MAX_EVIDENCE_CHUNKS:]
            step = Step(
                trace_id=trace.id,
                type=step_type,
                content=_span_content(span, attrs, step_type),
                evidence_chunks=evidence,
                latency_ms=(span["_end"] - span["_start"]) / 1_000_000,
                cost=_cost(attrs),
                created_at=_moment(span["_start"]),
            )
            step.judge_result = _judge_result(span, attrs, step.id)
            trace.steps.append(step)

        judged = [s.judge_result for s in trace.steps
                  if s.judge_result and s.judge_result.passed is not None]
        declared = _text(root["_attrs"].get("replaylens.trace.status"))
        if judged:
            trace.status = "flagged" if any(
                not r.passed for r in judged) else "passed"
        elif declared:
            trace.status = declared
        elif any((s.get("status") or {}).get("code") == 2
                 for s in group):
            trace.status = "error"
        traces.append(trace)
    return traces


def source_trace_tag(trace: Trace) -> str | None:
    """The dedupe tag carrying the source OTel traceId, if present."""
    return next((t for t in trace.tags
                 if t.startswith("otel-trace-")), None)
