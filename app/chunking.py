"""RAG chunking audit: grounded numbers, wrong chunk maths.

The judge checks whether an answer's numbers appear in the
evidence. It never works out a stride. So "a 10,000-token
document, chunk size 1,000 tokens, overlap 200 tokens, that
is 10 chunks" passes judging whenever 10 is grounded -- even
though each new chunk only advances 1,000 - 200 = 800 tokens,
so the document needs 1 + ceil((10,000 - 1,000) / 800) = 13
chunks. 10 is document / chunk size, the overlap forgotten --
exactly the error that under-sizes an ingestion job and its
embedding bill. The same gap covers a stride quoted as chunk
size + overlap, an overlap percentage taken over the stride
instead of the chunk, and a total embedded-token count that
prices the short last chunk as a full one.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence
(only sentences in a chunking context -- chunk size/overlap
or chunks with tokens -- so unrelated counts are not
flagged here):

- ``wrong_chunk_count`` -- 1 chunk when the document fits,
  else 1 + ceil((length - chunk size) / stride) with
  stride = chunk size - overlap. Overlap-forgotten
  (length / chunk size) and the un-rounded quotient named.
- ``wrong_stride`` -- chunk size - overlap; chunk size +
  overlap and the chunk size alone named.
- ``wrong_overlap_percent`` -- 100 * overlap / chunk size;
  overlap over stride and stride over chunk size named.
- ``wrong_total_embedded`` -- (chunks - 1) * chunk size +
  last chunk length, where the last chunk is what remains
  after (chunks - 1) strides. Pricing every chunk as full
  (chunks * chunk size) and the document length alone
  (overlap re-embedded for free) named.
- ``invalid_configuration`` -- a non-positive document
  length or chunk size, a negative overlap, or an overlap
  at least the chunk size (stride zero or negative: the
  splitter never advances).

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``chunking_error_rate`` is null then).

Honest scope: fixed-size splitting with a constant overlap
in one unit (tokens or characters, as stated) only.
Recursive/semantic splitters, separator-aware boundaries and
per-document metadata tokens are not parsed, so a real
splitter can produce a chunk or two more at boundaries.
"About" widens tolerance to 5%; otherwise tolerance is half
a unit of the last decimal shown.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

CHUNKING_KINDS = (
    "wrong_chunk_count",
    "wrong_stride",
    "wrong_overlap_percent",
    "wrong_total_embedded",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|equals?|of|comes?\s+to)\s*"
_OPT_CONN = r"\s*(?:is|are|=|:|of)?\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_UNIT = r"(?:tokens?|characters?|chars?|words?)"
_CONTEXT_RE = re.compile(
    r"\bchunk(?:s|ing|ed)?\b[^.]{0,60}"
    r"\b(?:overlap|stride|tokens?|characters?|size)\b"
    r"|\b(?:overlap|stride)\b[^.]{0,60}\bchunks?\b",
    re.IGNORECASE)

_LENGTH_RE = re.compile(
    rf"\b(?:document|text|file|corpus)\s+(?:of\s+)?"
    rf"({_NUM})\s*{_UNIT}\b"
    rf"|(?<![\w.])({_NUM})[-\s]{_UNIT}\s+"
    r"(?:document|text|file)\b"
    rf"|\b(?:document\s+)?length\b" + _OPT_CONN
    + rf"({_NUM})\s*{_UNIT}?\b",
    re.IGNORECASE)
_CHUNK_SIZE_RE = re.compile(
    rf"\bchunk\s+size\b" + _OPT_CONN + rf"({_NUM})\s*{_UNIT}?\b"
    rf"|\bchunks?\s+of\s+({_NUM})\s*{_UNIT}\b"
    rf"|(?<![\w.])({_NUM})[-\s]{_UNIT}\s+chunks?\b",
    re.IGNORECASE)
_OVERLAP_RE = re.compile(
    rf"\boverlap\b" + _OPT_CONN + rf"({_NUM})\s*{_UNIT}?\b"
    rf"|(?<![\w.])({_NUM})[-\s]{_UNIT}\s+overlap\b",
    re.IGNORECASE)

_COUNT_RE = re.compile(
    r"\b(?:number\s+of\s+chunks?|chunk\s+count|"
    r"total\s+chunks?)\b" + _CONN + _APPROX
    + rf"({_NUM})\b"
    + rf"|\b(?:that\s+is|gives?|produces?|yields?|makes?|"
    rf"needs?|requires?)\s+" + _APPROX + rf"({_NUM})\s+chunks?\b",
    re.IGNORECASE)
_STRIDE_RE = re.compile(
    r"\bstride\b" + _CONN + _APPROX + rf"({_NUM})\s*{_UNIT}?\b",
    re.IGNORECASE)
_OVERLAP_PCT_RE = re.compile(
    r"\boverlap\b[^.]{0,30}?" + _APPROX + rf"({_NUM})\s*%"
    + rf"|(?<![\w.])({_NUM})\s*%\s+overlap\b",
    re.IGNORECASE)
_TOTAL_RE = re.compile(
    r"\b(?:total\s+(?:embedded|indexed)\s+" + _UNIT
    + r"|embedded\s+" + _UNIT + r"|tokens?\s+embedded)\b"
    + _CONN + _APPROX + rf"({_NUM})\b",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _first(match):
    return next(g for g in match.groups() if g is not None)


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {}
    for field, pattern in (("length", _LENGTH_RE),
                           ("chunk_size", _CHUNK_SIZE_RE),
                           ("overlap", _OVERLAP_RE)):
        match = pattern.search(sentence)
        if match:
            values[field] = _num(_first(match))
    labels = {"length": "Document length",
              "chunk_size": "Chunk size",
              "overlap": "Overlap"}
    for field, label in labels.items():
        value = values.get(field)
        if value is None:
            continue
        if field == "overlap" and value < 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"Overlap of {_fmt(value)} is negative: "
                f"chunks cannot overlap by less than "
                f"nothing")]
        if field != "overlap" and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"{label} of {_fmt(value)} is not "
                f"positive: nothing to split")]
    if ("chunk_size" in values and "overlap" in values
            and values["overlap"] >= values["chunk_size"]):
        return None, [_issue(
            "invalid_configuration", claim,
            f"Overlap of {_fmt(values['overlap'])} is at "
            f"least the chunk size of "
            f"{_fmt(values['chunk_size'])}: the stride is "
            f"zero or negative, so the splitter never "
            f"advances")]
    return values, None


def _stride(values):
    return values["chunk_size"] - values["overlap"]


def _chunk_count(values):
    if values["length"] <= values["chunk_size"]:
        return 1
    return 1 + math.ceil(
        (values["length"] - values["chunk_size"])
        / _stride(values))


def _trap_text(claimed, tolerance, expected, traps):
    best = None
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _verdict(kind, label, claimed_raw, claim, approx,
             expected, unit, workings, traps):
    claimed = _num(claimed_raw)
    tolerance = _tolerance(claimed_raw, 1.0, expected, approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)} {unit}, not "
              f"{_fmt(claimed)} {unit} ({workings})")
    detail += _trap_text(claimed, tolerance, expected, traps)
    return [_issue(kind, claim, detail)]


def _workings(values):
    return (f"chunk size {_fmt(values['chunk_size'])} - "
            f"overlap {_fmt(values['overlap'])} = stride "
            f"{_fmt(_stride(values))}")


def _check_count(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not {"length", "chunk_size", "overlap"} <= values.keys():
        return []
    count = _chunk_count(values)
    traps = [
        (math.ceil(values["length"] / values["chunk_size"]),
         "the document divided by the chunk size -- the "
         "overlap forgotten: each new chunk only advances "
         f"by the stride of {_fmt(_stride(values))}, so "
         "more chunks are needed"),
        (float(math.floor(
            (values["length"] - values["chunk_size"])
            / _stride(values)) + 1),
         "the quotient rounded down -- a partial final "
         "chunk is still a chunk, so it rounds up"),
        (float(math.ceil(
            values["length"] / _stride(values))),
         "the length divided by the stride -- the first "
         "chunk covers a full chunk size, not one stride"),
    ]
    return _verdict(
        "wrong_chunk_count", "Chunk count", _first(match),
        claim, approx, float(count), "chunks",
        f"1 + ceil(({_fmt(values['length'])} - "
        f"{_fmt(values['chunk_size'])}) / "
        f"{_fmt(_stride(values))}); {_workings(values)}",
        traps)


def _check_stride(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not {"chunk_size", "overlap"} <= values.keys():
        return []
    traps = [
        (values["chunk_size"] + values["overlap"],
         "chunk size plus overlap -- the overlap is "
         "repeated, so each step advances by less than "
         "the chunk size, not more"),
        (values["chunk_size"],
         "the chunk size alone -- the overlap was never "
         "subtracted"),
        (values["overlap"],
         "the overlap itself, not the step between "
         "chunk starts"),
    ]
    return _verdict(
        "wrong_stride", "Stride", _first(match), claim,
        approx, _stride(values), "tokens",
        _workings(values), traps)


def _check_overlap_pct(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not {"chunk_size", "overlap"} <= values.keys():
        return []
    expected = 100 * values["overlap"] / values["chunk_size"]
    traps = [
        (100 * values["overlap"] / _stride(values),
         "the overlap as a share of the stride -- the "
         "percentage is of the chunk it repeats from"),
        (100 * _stride(values) / values["chunk_size"],
         "the stride as a share of the chunk -- that is "
         "the new material per chunk, the complement of "
         "the overlap"),
    ]
    return _verdict(
        "wrong_overlap_percent", "Overlap percentage",
        _first(match), claim, approx, expected, "%",
        f"100 * {_fmt(values['overlap'])} / "
        f"{_fmt(values['chunk_size'])}", traps)


def _check_total(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not {"length", "chunk_size", "overlap"} <= values.keys():
        return []
    count = _chunk_count(values)
    last = values["length"] - (count - 1) * _stride(values)
    total = (count - 1) * values["chunk_size"] + last
    traps = [
        (count * values["chunk_size"],
         "every chunk priced as full -- the last chunk "
         f"holds only {_fmt(last)} tokens"),
        (values["length"],
         "the document length alone -- the overlapped "
         "tokens are embedded again in the next chunk, "
         "so the bill is larger than the document"),
    ]
    return _verdict(
        "wrong_total_embedded", "Total embedded tokens",
        _first(match), claim, approx, total, "tokens",
        f"({_fmt(count)} - 1) * "
        f"{_fmt(values['chunk_size'])} + last chunk "
        f"{_fmt(last)}; {_workings(values)}", traps)


_CHECKS = (
    (_COUNT_RE, _check_count),
    (_STRIDE_RE, _check_stride),
    (_OVERLAP_PCT_RE, _check_overlap_pct),
    (_TOTAL_RE, _check_total),
)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    claimed_spans = []
    for pattern, check in _CHECKS:
        for match in pattern.finditer(sentence):
            if any(match.start() < end
                   and start < match.end()
                   for start, end in claimed_spans):
                continue
            claimed_spans.append(match.span())
            results.extend(check(
                sentence, match, claim, approx))
    return results


def extract_chunking(content: str) -> list[dict]:
    """Stated RAG chunking claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step chunking issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_chunking(step.content)
        results.append({
            "step": step,
            "chunking_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def chunking(traces, *,
             agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong RAG chunking maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in CHUNKING_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "chunking_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["chunking_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["chunking_claims_checked"] += checked
            if not result["issues"]:
                continue
            agent["steps_with_errors"] += 1
            agent["errors"] += len(result["issues"])
            traces_affected.add(trace.id)
            for issue in result["issues"]:
                by_kind[issue["kind"]] += 1
            worst.append({
                "trace_id": trace.id, "step_id": step.id,
                "agent_name": trace.agent_name,
                "input_preview": _preview(trace.input),
                "output_preview": _preview(step.content),
                "evidence_chunks": len(step.evidence_chunks),
                "chunking_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong chunk maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["chunking_claims_checked"]
        by_agent.append({
            **agent, "chunking_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["chunking_error_rate"] is None,
        -(a["chunking_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_chunking_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_chunking_claims": steps_with_claims,
        "chunking_claims_checked": claims_checked,
        "chunking_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "chunking_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated RAG chunking claims in output steps "
            "are recomputed from the document length, "
            "chunk size and overlap stated with them: "
            "the stride is chunk size - overlap and the "
            "chunk count is 1 + ceil((length - chunk "
            "size) / stride), so a 10,000-token document "
            "at chunk size 1,000 with overlap 200 needs "
            "13 chunks, not 10 (document / chunk size, "
            "the overlap forgotten). Overlap percentage "
            "is of the chunk size, and total embedded "
            "tokens prices the short last chunk at its "
            "real length. Fixed-size splitting only -- "
            "recursive or semantic splitters can differ "
            "at boundaries. The judge checks that "
            "numbers appear in evidence, never works out "
            "a stride, so wrong chunk maths passes "
            "judging whenever its numbers are grounded "
            "-- judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
