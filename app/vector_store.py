"""Vector-store memory audit: grounded, wrong index sizing.

The judge checks whether an answer's numbers appear in the
evidence. It never multiplies a vector count by a dimension
by a byte width. So "1,000,000 vectors, 1,536 dimensions,
float32, total memory 0.768 GB" passes judging whenever
0.768 is grounded -- even though the raw vectors alone are
1,000,000 * 1,536 * 4 bytes = 6.144 GB. 0.768 GB is the
32 *bits* of float32 read as if the total were in bits and
then labelled bytes, an 8x underestimate -- exactly the
kind of error that makes an index not fit on the machine
it was sized for. The same gap covers forgetting the
dimension entirely (1,000,000 * 4 bytes = 4 MB), pricing
float32 as float16 (half the true size), and sizing how
many vectors fit in a memory budget on one dimension alone.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence (only sentences in a vector-store context --
vectors/embeddings with dimensions, memory or storage --
so unrelated memory figures are not flagged here):

- ``wrong_total_memory`` -- vectors * dimensions * bytes
  per value. Bits-read-as-bytes (8x too small),
  dimension-forgotten and wrong-precision values named.
  Decimal units (KB/MB/GB/TB = powers of 1,000) and
  binary units (KiB/MiB/GiB/TiB = powers of 1,024) are
  both parsed as stated.
- ``wrong_memory_per_vector`` -- dimensions * bytes per
  value; quoting the byte width alone is named.
- ``wrong_max_vectors`` -- floor(memory budget /
  (dimensions * bytes per value)); only an overstated
  maximum is flagged, since index overhead shrinks what
  fits.
- ``wrong_vectors_per_gb`` -- 1,000,000,000 /
  (dimensions * bytes per value).
- ``invalid_configuration`` -- a non-positive vector
  count, dimension, byte width or memory budget.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``vector_store_error_rate`` is null then).

Honest scope: this is the raw vector payload only. HNSW
graph links, IVF centroids, metadata, replicas and
quantization codebooks all add memory on top, so the true
index is larger than the figure checked here -- which is
why only an overstated maximum-vectors claim is flagged.
Product quantization / scalar quantization beyond a stated
byte width, and sparse vectors, are not parsed. "About"
widens tolerance to 5%; otherwise tolerance is half a
unit of the last decimal shown.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

VECTOR_STORE_KINDS = (
    "wrong_total_memory",
    "wrong_memory_per_vector",
    "wrong_max_vectors",
    "wrong_vectors_per_gb",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|equals?|of|comes?\s+to|takes?|needs?|requires?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:vectors?|embeddings?)\b[^.]{0,60}"
    r"\b(?:dimensions?|dims?|memory|storage|bytes?|gb|mb)\b"
    r"|\b(?:vector\s+(?:store|index|database)|"
    r"embedding\s+(?:store|index|memory|storage)|"
    r"(?:maximum|max)\s+(?:vectors?|embeddings?)|"
    r"(?:vectors?|embeddings?)\s+per\s+gb)\b",
    re.IGNORECASE)

_UNITS = {"b": 1.0, "byte": 1.0, "bytes": 1.0,
          "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12,
          "kib": 1024.0, "mib": 1024.0 ** 2,
          "gib": 1024.0 ** 3, "tib": 1024.0 ** 4}
_SIZE = _APPROX + rf"({_NUM})\s*(KiB|MiB|GiB|TiB|KB|MB|GB|TB|bytes?|B)\b"
_DTYPES = {"float32": 4.0, "fp32": 4.0, "float": 4.0,
           "float16": 2.0, "fp16": 2.0, "bfloat16": 2.0,
           "bf16": 2.0, "int8": 1.0, "uint8": 1.0,
           "float64": 8.0, "fp64": 8.0, "double": 8.0}

_VECTORS_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s*(million|thousand|billion)?\s*"
    r"(?:vectors?|embeddings?)\b"
    rf"|\b(?:vectors?|embeddings?)\s*(?:count\s*)?"
    + _CONN + rf"({_NUM})\s*(million|thousand|billion)?\b",
    re.IGNORECASE)
_DIMS_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s*(?:dimensions?|dims?)\b"
    rf"|\bdimension(?:ality)?\b" + _CONN + rf"({_NUM})\b"
    rf"|\b({_NUM})[-\s]dimensional\b",
    re.IGNORECASE)
_DTYPE_RE = re.compile(
    r"\b(float32|fp32|float16|fp16|bfloat16|bf16|int8|"
    r"uint8|float64|fp64|double|float)\b",
    re.IGNORECASE)
_BYTES_PER_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s*bytes?\s+per\s+"
    r"(?:dimension|value|element|component)\b"
    rf"|\b({_NUM})[-\s]bit\b",
    re.IGNORECASE)
_BUDGET_RE = re.compile(
    r"\b(?:with|in|budget\s+of|memory\s+budget\s+of)\s+"
    + _SIZE + r"(?:\s+of\s+(?:memory|ram))?\b",
    re.IGNORECASE)

_TOTAL_RE = re.compile(
    r"\b(?:total\s+)?(?:memory|storage|index\s+size|"
    r"raw\s+size|size)\b" + _CONN + _SIZE
    + r"|\b(?:takes?|needs?|requires?|uses?)\s+" + _SIZE
    + r"(?:\s+of\s+(?:memory|storage|ram))?\b",
    re.IGNORECASE)
_PER_VECTOR_RE = re.compile(
    r"\b(?:memory|storage|size)\s+per\s+"
    r"(?:vector|embedding)\b" + _CONN + _SIZE
    + r"|\bper[-\s](?:vector|embedding)\s+"
    r"(?:memory|storage|size)\b" + _CONN + _SIZE
    + r"|\beach\s+(?:vector|embedding)\s+"
    r"(?:takes?|needs?|uses?|is)\s+" + _SIZE,
    re.IGNORECASE)
_MAX_RE = re.compile(
    r"\b(?:maximum|max)\s+(?:vectors?|embeddings?)\s+"
    r"(?:is\s+)?" + _APPROX + rf"({_NUM})\b"
    + r"|\b(?:maximum|max|at\s+most)\s+(?:of\s+)?"
    + _APPROX + rf"({_NUM})\s*(?:vectors?|embeddings?)\b"
    + r"|\bcan\s+(?:store|hold|fit)\s+"
    + _APPROX + rf"({_NUM})\s*(?:vectors?|embeddings?)\b",
    re.IGNORECASE)
_PER_GB_RE = re.compile(
    r"\b(?:vectors?|embeddings?)\s+per\s+gb\b" + _CONN
    + _APPROX + rf"({_NUM})\b"
    + rf"|(?<![\w.])({_NUM})\s*(?:vectors?|embeddings?)\s+"
    r"per\s+gb\b",
    re.IGNORECASE)

_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {}
    match = _VECTORS_RE.search(sentence)
    if match:
        groups = match.groups()
        raw = groups[0] or groups[2]
        scale_word = groups[1] or groups[3]
        values["vectors"] = _num(raw) * _SCALE.get(
            (scale_word or "").lower(), 1.0)
    match = _DIMS_RE.search(sentence)
    if match:
        raw = next(g for g in match.groups() if g is not None)
        values["dimensions"] = _num(raw)
    match = _BYTES_PER_RE.search(sentence)
    if match:
        if match.group(1) is not None:
            values["bytes_per_value"] = _num(match.group(1))
        else:  # "32-bit" is 4 bytes, not 32.
            values["bytes_per_value"] = _num(match.group(2)) / 8
    else:
        match = _DTYPE_RE.search(sentence)
        if match:
            values["bytes_per_value"] = _DTYPES[
                match.group(1).lower()]
    match = _BUDGET_RE.search(sentence)
    if match:
        raw, unit = match.group(1), match.group(2)
        values["budget_bytes"] = _num(raw) * _UNITS[
            unit.lower()]
    labels = {"vectors": "Vector count",
              "dimensions": "Dimension",
              "bytes_per_value": "Bytes per value",
              "budget_bytes": "Memory budget"}
    for field, label in labels.items():
        value = values.get(field)
        if value is not None and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"{label} of {_fmt(value)} is not "
                f"positive: no such index exists")]
    return values, None


def _per_vector(values):
    return values["dimensions"] * values["bytes_per_value"]


def _ready(values):
    return {"dimensions", "bytes_per_value"} <= values.keys()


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


def _verdict(kind, label, claimed_raw, factor, claim,
             approx, expected, unit, workings, traps,
             mode="exact"):
    claimed = _num(claimed_raw) * factor
    tolerance = _tolerance(claimed_raw, factor, expected,
                           approx)
    if mode == "upper":
        correct = claimed <= expected + tolerance
    else:
        correct = abs(claimed - expected) <= tolerance
    if correct:
        return [{"kind": None, "claim": claim}]
    lead = (f"{label} is at most {_fmt(expected)} {unit}"
            if mode == "upper"
            else f"{label} is {_fmt(expected)} {unit}")
    detail = (f"{lead}, not {_fmt(claimed)} {unit} "
              f"({workings})")
    detail += _trap_text(claimed, tolerance, expected,
                         traps)
    return [_issue(kind, claim, detail)]


def _workings(values):
    return (f"{_fmt(values['dimensions'])} dimensions * "
            f"{_fmt(values['bytes_per_value'])} bytes")


def _check_total(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _ready(values) or "vectors" not in values:
        return []
    raw = next(g for g in match.groups()
               if g is not None and _is_number(g))
    unit = match.groups()[match.groups().index(raw) + 1]
    total = values["vectors"] * _per_vector(values)
    traps = [
        (total / 8,
         "the bit count labelled as bytes -- float32 is "
         "32 bits = 4 bytes, so this is 8x too small and "
         "the index will not fit"),
        (values["vectors"] * values["bytes_per_value"],
         "one dimension alone -- every one of the "
         f"{_fmt(values['dimensions'])} dimensions is "
         "stored per vector"),
        (total / 2,
         "half the true size -- that is the next "
         "precision down (float16 for float32)"),
        (total * 2,
         "double the true size -- that is the next "
         "precision up"),
        (_per_vector(values),
         "one vector alone -- the vector count was "
         "never multiplied in"),
    ]
    return _verdict(
        "wrong_total_memory", "Total raw vector memory",
        raw, _UNITS[unit.lower()], claim, approx, total,
        "bytes",
        f"{_fmt(values['vectors'])} vectors * "
        + _workings(values), traps)


def _is_number(raw):
    try:
        _num(raw)
        return True
    except (ValueError, AttributeError):
        return False


def _check_per_vector(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _ready(values):
        return []
    raw = next(g for g in match.groups()
               if g is not None and _is_number(g))
    unit = match.groups()[match.groups().index(raw) + 1]
    traps = [
        (values["bytes_per_value"],
         "the byte width of one value alone -- a vector "
         f"holds {_fmt(values['dimensions'])} of them"),
        (_per_vector(values) / 8,
         "the bit count labelled as bytes -- 8x too "
         "small"),
        (values["dimensions"],
         "the dimension count read as bytes -- each "
         "dimension takes "
         f"{_fmt(values['bytes_per_value'])} bytes"),
    ]
    return _verdict(
        "wrong_memory_per_vector", "Memory per vector",
        raw, _UNITS[unit.lower()], claim, approx,
        _per_vector(values), "bytes", _workings(values),
        traps)


def _check_max(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _ready(values) or "budget_bytes" not in values:
        return []
    raw = next(g for g in match.groups() if g is not None)
    expected = math.floor(
        values["budget_bytes"] / _per_vector(values))
    traps = [
        (float(math.floor(values["budget_bytes"]
                          / values["bytes_per_value"])),
         "the sizing on one dimension alone -- every "
         "dimension is stored per vector"),
        (float(math.floor(values["budget_bytes"]
                          / (_per_vector(values) / 8))),
         "the sizing with bits read as bytes -- 8x too "
         "many vectors for the budget"),
    ]
    return _verdict(
        "wrong_max_vectors", "Maximum vectors", raw, 1.0,
        claim, approx, float(expected), "vectors",
        f"floor(budget / memory per vector) = "
        f"floor({_fmt(values['budget_bytes'])} / "
        f"{_fmt(_per_vector(values))}); index overhead "
        f"shrinks this further", traps, mode="upper")


def _check_per_gb(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _ready(values):
        return []
    raw = next(g for g in match.groups() if g is not None)
    traps = [
        (1e9 / values["bytes_per_value"],
         "the sizing on one dimension alone"),
        (_per_vector(values),
         "the bytes per vector itself -- vectors per GB "
         "is 1,000,000,000 divided by that"),
    ]
    return _verdict(
        "wrong_vectors_per_gb", "Vectors per GB", raw, 1.0,
        claim, approx, 1e9 / _per_vector(values),
        "vectors",
        f"1,000,000,000 / ({_workings(values)})", traps)


_CHECKS = (
    (_PER_VECTOR_RE, _check_per_vector),
    (_MAX_RE, _check_max),
    (_PER_GB_RE, _check_per_gb),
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


def extract_vector_store(content: str) -> list[dict]:
    """Stated vector-store memory claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step vector-store issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_vector_store(step.content)
        results.append({
            "step": step,
            "vector_store_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def vector_store(traces, *,
                 agent_name: str | None = None,
                 tag: str | None = None,
                 limit: int = 10) -> dict:
    """Audit output steps for wrong vector-store sizing."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in VECTOR_STORE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "vector_store_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["vector_store_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["vector_store_claims_checked"] += checked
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
                "vector_store_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong sizing
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["vector_store_claims_checked"]
        by_agent.append({
            **agent, "vector_store_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["vector_store_error_rate"] is None,
        -(a["vector_store_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_vector_store_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_vector_store_claims": steps_with_claims,
        "vector_store_claims_checked": claims_checked,
        "vector_store_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "vector_store_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated vector-store memory claims in output "
            "steps are recomputed from the vector count, "
            "dimension and byte width stated with them: "
            "raw memory is vectors * dimensions * bytes "
            "per value, so 1,000,000 vectors of 1,536 "
            "dimensions in float32 is 6.144 GB, not "
            "0.768 GB (the 32 bits read as bytes, 8x too "
            "small) and not 4 MB (one dimension alone). "
            "Memory per vector is dimensions * bytes, a "
            "memory budget fits floor(budget / memory "
            "per vector) vectors, and vectors per GB is "
            "1,000,000,000 / memory per vector. This is "
            "the raw payload only -- HNSW links, "
            "metadata and replicas add more, so only an "
            "overstated maximum is flagged. The judge "
            "checks that numbers appear in evidence, "
            "never multiplies a count by a dimension, so "
            "wrong sizing passes judging whenever its "
            "numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. "
            "Correct claims are counted, so the rate is "
            "null -- not zero -- when none was stated."),
    }
