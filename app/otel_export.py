"""OpenTelemetry (OTLP/JSON) export of one trace.

ReplayLens traces are useful inside ReplayLens; teams that already run
an observability stack (Grafana Tempo, Jaeger, Honeycomb, an OTel
Collector) want the same run as standard spans. ``GET
/traces/{id}/otel`` therefore renders one trace as an OTLP/JSON
``ExportTraceServiceRequest`` payload -- the JSON encoding a Collector's
OTLP/HTTP receiver accepts -- with no OpenTelemetry SDK dependency:
the payload is plain dicts built here.

Mapping, and its honest limits:

- One root span for the agent run, one child span per recorded step,
  in recorded order. Span/trace IDs are deterministic hashes of the
  ReplayLens IDs (OTel IDs are 16/8 bytes of hex; ReplayLens IDs are
  12 hex chars), so re-exporting the same trace yields the same IDs
  and the original ID rides along as a ``replaylens.*`` attribute.
- Step start times are the recorded ``created_at`` (when the step was
  ingested); end time is start + the agent-reported ``latency_ms``.
  ReplayLens does not record true wall-clock span boundaries, so a
  step reported with 0 ms latency exports as a zero-duration span --
  stated here rather than inventing a duration.
- Judge verdicts map to span status (flagged = ERROR with the flag
  kinds as the message, passed = OK, unjudged = UNSET) and each
  flagged claim becomes a span event, so a flagged run is findable by
  status in a tracing backend.
- Attributes use ``gen_ai.*`` names where the OpenTelemetry GenAI
  semantic conventions have one (``gen_ai.agent.name``,
  ``gen_ai.operation.name``) and ``replaylens.*`` for the rest
  (groundedness, flagged claims, cost). Content attributes carry the
  stored text, so ingestion redaction applies to the export too;
  long content is truncated to keep span payloads bounded.

The reverse direction lives in app/otel_import.py (POST /otel/import),
which reads this payload back -- evidence chunks ride along as a
``replaylens.step.evidence`` array attribute so a round-trip keeps
what the judge needs. Nothing here claims the payload was verified
against a live Collector -- it is pinned by structural tests against
the OTLP/JSON shape.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

from .models import Step, Trace

# Bound span attribute payloads; the full text stays in ReplayLens and
# in the versioned JSON export.
MAX_CONTENT_CHARS = 2000


def _hex_id(seed: str, hex_chars: int) -> str:
    """Deterministic non-zero hex ID of the requested length."""
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:hex_chars]
    if set(digest) == {"0"}:  # OTel forbids all-zero IDs
        digest = digest[:-1] + "1"
    return digest


def _unix_nano(moment: datetime) -> str:
    """OTLP/JSON encodes fixed64 timestamps as decimal strings."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    # Integer arithmetic: float timestamp() * 1e9 loses nanosecond
    # precision and makes reported durations come out a hair short.
    delta = moment - datetime(1970, 1, 1, tzinfo=timezone.utc)
    nanos = (delta.days * 86_400 + delta.seconds) * 1_000_000_000 \
        + delta.microseconds * 1_000
    return str(nanos)


def _attr(key: str, value) -> dict:
    if isinstance(value, bool):
        encoded = {"boolValue": value}
    elif isinstance(value, int):
        encoded = {"intValue": str(value)}
    elif isinstance(value, float):
        encoded = {"doubleValue": value}
    elif isinstance(value, (list, tuple)):
        encoded = {"arrayValue": {"values": [
            _attr("", item)["value"] for item in value]}}
    else:
        encoded = {"stringValue": str(value)}
    return {"key": key, "value": encoded}


def _truncate(text: str) -> str:
    if len(text) <= MAX_CONTENT_CHARS:
        return text
    return text[:MAX_CONTENT_CHARS] + "…[truncated]"


def _step_span(trace: Trace, step: Step, sequence: int,
               trace_id: str, root_span_id: str) -> dict:
    start = step.created_at
    end = start + timedelta(milliseconds=step.latency_ms or 0)
    attributes = [
        _attr("replaylens.trace.id", trace.id),
        _attr("replaylens.step.id", step.id),
        _attr("replaylens.step.type", step.type.value),
        _attr("replaylens.step.sequence", sequence),
        _attr("replaylens.step.content", _truncate(step.content)),
        _attr("replaylens.step.evidence_chunks",
              len(step.evidence_chunks)),
        _attr("replaylens.step.evidence",
              [_truncate(c) for c in step.evidence_chunks]),
        _attr("replaylens.step.latency_ms", float(step.latency_ms or 0)),
        _attr("replaylens.step.cost_usd", float(step.cost or 0)),
    ]
    span = {
        "traceId": trace_id,
        "spanId": _hex_id(f"step:{step.id}", 16),
        "parentSpanId": root_span_id,
        "name": f"{step.type.value} step",
        "kind": 1,  # SPAN_KIND_INTERNAL
        "startTimeUnixNano": _unix_nano(start),
        "endTimeUnixNano": _unix_nano(end),
        "attributes": attributes,
        "status": {"code": 0},  # STATUS_CODE_UNSET until judged
    }
    result = step.judge_result
    if result is not None and result.passed is not None:
        attributes.append(_attr("replaylens.judge.name", result.judge))
        attributes.append(
            _attr("replaylens.judge.passed", bool(result.passed)))
        for key, score in (
                ("groundedness", result.groundedness_score),
                ("relevance", result.relevance_score),
                ("instruction_following",
                 result.instruction_following_score)):
            if score is not None:
                attributes.append(
                    _attr(f"replaylens.judge.{key}_score", float(score)))
        attributes.append(_attr("replaylens.judge.flagged_claims",
                                len(result.flagged_claims)))
        if result.passed:
            span["status"] = {"code": 1}  # STATUS_CODE_OK
        else:
            kinds = sorted({c.kind for c in result.flagged_claims})
            span["status"] = {
                "code": 2,  # STATUS_CODE_ERROR
                "message": "judge flagged: " + ", ".join(kinds),
            }
            span["events"] = [{
                "timeUnixNano": _unix_nano(end),
                "name": "replaylens.flagged_claim",
                "attributes": [
                    _attr("replaylens.flagged_claim.kind", claim.kind),
                    _attr("replaylens.flagged_claim.claim",
                          _truncate(claim.claim)),
                    _attr("replaylens.flagged_claim.reason",
                          _truncate(claim.reason)),
                    _attr("replaylens.flagged_claim.overlap",
                          float(claim.overlap)),
                ],
            } for claim in result.flagged_claims]
    return span


def build_otlp_export(trace: Trace, service_version: str) -> dict:
    """Render one trace as an OTLP/JSON trace export payload."""
    trace_id = _hex_id(f"trace:{trace.id}", 32)
    root_span_id = _hex_id(f"root:{trace.id}", 16)
    step_spans = [
        _step_span(trace, step, index, trace_id, root_span_id)
        for index, step in enumerate(trace.steps)
    ]
    root_start = trace.created_at
    root_end = root_start
    for step in trace.steps:
        step_end = step.created_at + timedelta(
            milliseconds=step.latency_ms or 0)
        if step_end > root_end:
            root_end = step_end
    flagged = any(
        s.judge_result is not None and s.judge_result.passed is False
        for s in trace.steps)
    root_span = {
        "traceId": trace_id,
        "spanId": root_span_id,
        "name": f"agent {trace.agent_name}",
        "kind": 1,  # SPAN_KIND_INTERNAL
        "startTimeUnixNano": _unix_nano(root_start),
        "endTimeUnixNano": _unix_nano(root_end),
        "attributes": [
            _attr("gen_ai.operation.name", "invoke_agent"),
            _attr("gen_ai.agent.name", trace.agent_name),
            _attr("replaylens.trace.id", trace.id),
            _attr("replaylens.trace.status", trace.status),
            _attr("replaylens.trace.input", _truncate(trace.input)),
            _attr("replaylens.trace.tags", list(trace.tags)),
            _attr("replaylens.trace.steps", len(trace.steps)),
            _attr("replaylens.trace.total_latency_ms",
                  float(sum(s.latency_ms or 0 for s in trace.steps))),
            _attr("replaylens.trace.total_cost_usd",
                  float(sum(s.cost or 0 for s in trace.steps))),
        ],
        "status": ({"code": 2,
                    "message": "judge flagged at least one step"}
                   if flagged else {"code": 0}),
    }
    return {
        "resourceSpans": [{
            "resource": {"attributes": [
                _attr("service.name", "replaylens-ai"),
                _attr("service.version", service_version),
            ]},
            "scopeSpans": [{
                "scope": {"name": "replaylens-ai",
                          "version": service_version},
                "spans": [root_span, *step_spans],
            }],
        }],
    }
