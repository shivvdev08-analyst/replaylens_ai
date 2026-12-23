"""KV-cache audit: grounded, wrong cache-memory maths.

The judge checks whether an answer's numbers appear in the
evidence. It never sizes a cache. So "32 layers, 8 kv
heads, head dimension 128, sequence length 4096, fp16, the
kv cache size is 268435456 bytes" passes judging whenever
those numbers are grounded -- even though every layer
stores a key and a value for every token, so the cache is
2 * 32 * 8 * 128 * 4096 * 2 = 536,870,912 bytes (0.5
GiB): 268,435,456 counts the keys only and forgets the
values. The same gap covers sizing with the query-head
count under grouped-query attention (the cache holds the
fewer kv heads), counting fp16 as 16 bytes instead of 16
bits, forgetting the batch, and quoting a binary size in
decimal units (0.500 GB is not 0.5 GiB).

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence (only sentences in a KV-cache context):

- ``wrong_kv_cache_size`` -- 2 * layers * kv_heads *
  head_dim * seq_len * batch * bytes_per_element. The
  factor 2 (K only), query heads in place of kv heads,
  bits counted as bytes, a forgotten batch, the per-layer
  size and decimal/binary unit confusion are named.
  Claimed sizes may use bytes, KB/MB/GB/TB (powers of
  1000) or KiB/MiB/GiB/TiB (powers of 1024); a bare
  number is read as bytes. Batch defaults to 1 when not
  stated, since a cache size is conventionally quoted per
  sequence.
- ``wrong_per_token_size`` -- 2 * layers * kv_heads *
  head_dim * bytes_per_element, times the batch only
  when a batch is stated in the same sentence.
- ``wrong_per_layer_size`` -- the total for one layer:
  2 * kv_heads * head_dim * seq_len * batch *
  bytes_per_element.
- ``invalid_configuration`` -- a non-positive or
  non-integer layer/head/head-dimension/sequence/batch
  count, or a non-positive bytes-per-element.

Precision may be stated as fp16/bf16/float16 (2 bytes),
fp32/float32 (4), int8/fp8 (1), fp64 (8), a bit width
such as 16-bit, or an explicit bytes-per-element; with
no precision stated the claim is not recomputed, since
the byte size is then unknown.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``kv_cache_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and
its inputs in one sentence are recomputed, for a plain
dense cache. Paged-attention block overhead and
fragmentation, sliding-window or otherwise capped
caches, MLA latent compression, prefix sharing,
quantised-cache scales/zero-points, unit abbreviations
read case-insensitively (so Mb is read as MB, not
megabits) and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _preview
from .models import StepType

KV_CACHE_KINDS = (
    "wrong_kv_cache_size",
    "wrong_per_token_size",
    "wrong_per_layer_size",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CACHE = r"(?:kv[-\s]?cache|key[-\s]value\s+cache)"
_CONTEXT_RE = re.compile(_CACHE, re.IGNORECASE)

# Claimed-size units, in bytes. Decimal and binary units
# are distinct: GB is 1000**3, GiB is 1024**3.
_UNITS = {
    "byte": 1.0, "bytes": 1.0, "b": 1.0,
    "bit": 1 / 8, "bits": 1 / 8,
    "kb": 1000.0, "kilobyte": 1000.0,
    "kilobytes": 1000.0,
    "mb": 1000.0 ** 2, "megabyte": 1000.0 ** 2,
    "megabytes": 1000.0 ** 2,
    "gb": 1000.0 ** 3, "gigabyte": 1000.0 ** 3,
    "gigabytes": 1000.0 ** 3,
    "tb": 1000.0 ** 4, "terabyte": 1000.0 ** 4,
    "terabytes": 1000.0 ** 4,
    "kib": 1024.0, "kibibyte": 1024.0,
    "kibibytes": 1024.0,
    "mib": 1024.0 ** 2, "mebibyte": 1024.0 ** 2,
    "mebibytes": 1024.0 ** 2,
    "gib": 1024.0 ** 3, "gibibyte": 1024.0 ** 3,
    "gibibytes": 1024.0 ** 3,
    "tib": 1024.0 ** 4, "tebibyte": 1024.0 ** 4,
    "tebibytes": 1024.0 ** 4,
}
# The unit the claim would be right in, if decimal and
# binary were confused.
_COUNTERPART = {
    "kb": "KiB", "kilobyte": "KiB", "kilobytes": "KiB",
    "mb": "MiB", "megabyte": "MiB", "megabytes": "MiB",
    "gb": "GiB", "gigabyte": "GiB", "gigabytes": "GiB",
    "tb": "TiB", "terabyte": "TiB", "terabytes": "TiB",
    "kib": "KB", "kibibyte": "KB", "kibibytes": "KB",
    "mib": "MB", "mebibyte": "MB", "mebibytes": "MB",
    "gib": "GB", "gibibyte": "GB", "gibibytes": "GB",
    "tib": "TB", "tebibyte": "TB", "tebibytes": "TB",
}
_UNIT = (
    r"((?:kibibytes?|mebibytes?|gibibytes?|tebibytes?|"
    r"kilobytes?|megabytes?|gigabytes?|terabytes?|"
    r"kib|mib|gib|tib|kb|mb|gb|tb|bytes?|bits?|b)\b)")
# A bare claimed number must not be an input count.
_NOT_INPUT = (
    r"(?!\s*(?:layers?|heads?|tokens?|sequences?|"
    r"dimensions?)\b)")

_SIZE = r"(?:\s*(?:size|memory|footprint|usage))?"
_CLAIM_TAIL = (
    _CONN + _APPROX + rf"({_NUM})\s*{_UNIT}?" + _NOT_INPUT)
_TOTAL_RE = re.compile(
    rf"\b(?:total\s+)?{_CACHE}{_SIZE}" + _CLAIM_TAIL
    + rf"|\b(?:memory|size)\s+for\s+(?:the\s+)?{_CACHE}"
    + _CLAIM_TAIL
    + rf"|\b{_CACHE}{_SIZE}\s+"
    r"(?:needs?|uses?|takes?|requires?|of)\s*"
    + _APPROX + rf"({_NUM})\s*{_UNIT}?" + _NOT_INPUT,
    re.IGNORECASE)
_PER_TOKEN_RE = re.compile(
    rf"\b(?:{_CACHE}|cache){_SIZE}\s+per\s+token"
    + _CLAIM_TAIL
    + rf"|\bper[-\s]token\s+(?:{_CACHE}|cache){_SIZE}"
    + _CLAIM_TAIL,
    re.IGNORECASE)
_PER_LAYER_RE = re.compile(
    rf"\b(?:{_CACHE}|cache){_SIZE}\s+per\s+layer"
    + _CLAIM_TAIL
    + rf"|\bper[-\s]layer\s+(?:{_CACHE}|cache){_SIZE}"
    + _CLAIM_TAIL,
    re.IGNORECASE)


def _input_re(names):
    return re.compile(
        rf"\b(?:{names})\s*(?:is|=|:)?\s*({_NUM})",
        re.IGNORECASE)


_FIELD_RES = {
    "layers": re.compile(
        rf"\b(?:number\s+of\s+layers|layer\s+count|layers|"
        rf"num_layers|n_layers|num_hidden_layers)"
        rf"\s*(?:is|=|:)?\s*({_NUM})"
        rf"|\b({_NUM})\s+layers\b", re.IGNORECASE),
    "kv_heads": re.compile(
        rf"\b(?:num_key_value_heads|num_kv_heads|"
        rf"n_kv_heads|(?:kv|key[-\s]value)[-\s]?"
        rf"heads?(?:\s+count)?)"
        rf"\s*(?:is|=|:)?\s*({_NUM})"
        rf"|\b({_NUM})\s+(?:kv|key[-\s]value)\s+heads?\b",
        re.IGNORECASE),
    "query_heads": re.compile(
        rf"\b(?:num_attention_heads|num_query_heads|"
        rf"(?:query|q|attention)[-\s]heads?(?:\s+count)?)"
        rf"\s*(?:is|=|:)?\s*({_NUM})"
        rf"|\b({_NUM})\s+(?:query|attention)\s+heads?\b",
        re.IGNORECASE),
    "head_dim": _input_re(
        r"head\s+(?:dimension|dim)|head_dim|d_head|"
        r"dimension\s+per\s+head"),
    "seq_len": re.compile(
        rf"\b(?:sequence\s+length|seq[_\s]len|"
        rf"context\s+(?:length|window|size)|"
        rf"max_seq_len)"
        rf"\s*(?:is|=|:)?\s*({_NUM})"
        rf"|\b({_NUM})[-\s]token\s+(?:context|sequence)\b"
        rf"|\b(?:context|sequence)\s+of\s+({_NUM})"
        rf"(?:\s+tokens?)?\b"
        rf"|\b({_NUM})\s+tokens\b", re.IGNORECASE),
    "batch": _input_re(r"batch(?:\s+size|_size)?|batch\s+of"),
    "bytes_per_element": re.compile(
        rf"\bbytes\s*(?:per|/)\s*element"
        rf"\s*(?:is|=|:)?\s*({_NUM})"
        rf"|\b({_NUM})\s+bytes\s*(?:per|/)\s*element\b"
        rf"|\belement\s+size\s*(?:is|=|:)?\s*({_NUM})"
        rf"\s*bytes?\b", re.IGNORECASE),
}
_WHOLE_FIELDS = ("layers", "kv_heads", "query_heads",
                 "head_dim", "seq_len", "batch")

_PRECISION_RES = (
    (re.compile(r"\b(?:fp16|bf16|bfloat16|float16|"
                r"half[-\s]precision)\b", re.IGNORECASE), 2.0),
    (re.compile(r"\b(?:fp32|float32|"
                r"single[-\s]precision)\b", re.IGNORECASE), 4.0),
    (re.compile(r"\b(?:int8|fp8|float8)\b",
                re.IGNORECASE), 1.0),
    (re.compile(r"\b(?:fp64|float64|"
                r"double[-\s]precision)\b", re.IGNORECASE), 8.0),
    (re.compile(r"\b16[-\s]bits?\b", re.IGNORECASE), 2.0),
    (re.compile(r"\b32[-\s]bits?\b", re.IGNORECASE), 4.0),
    (re.compile(r"\b8[-\s]bits?\b", re.IGNORECASE), 1.0),
)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _value(pattern, sentence):
    match = pattern.search(sentence)
    if not match:
        return None
    for group in match.groups():
        if group is not None:
            return float(group.replace(",", ""))
    return None


def _human(size: float) -> str:
    for unit, factor in (("TiB", 1024.0 ** 4),
                         ("GiB", 1024.0 ** 3),
                         ("MiB", 1024.0 ** 2),
                         ("KiB", 1024.0)):
        if abs(size) >= factor:
            return f"{size / factor:,.6g} {unit}"
    return f"{_fmt(size)} bytes"


def _tolerance(claimed_raw, factor, expected, approx):
    if approx:
        return max(abs(expected) * 0.05, 0.01) + 1e-9
    raw = claimed_raw.replace(",", "")
    if "." in raw:
        places = len(raw.split(".", 1)[1].strip())
        return 0.5 * 10 ** -places * factor + 1e-9
    return 0.5 * factor + 1e-9


def _verdict(kind, label, claimed_raw, unit, claim, approx,
             expected, workings, traps):
    factor = _UNITS[unit.lower()] if unit else 1.0
    claimed = float(claimed_raw.replace(",", "")) * factor
    tolerance = _tolerance(claimed_raw, factor, expected,
                           approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)} bytes "
              f"({_human(expected)}), not "
              f"{_fmt(claimed)} bytes ({workings})")
    best = None
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    if best is not None:
        detail += f" -- the claimed value is {best[1]}"
    elif unit and unit.lower() in _COUNTERPART:
        other = _COUNTERPART[unit.lower()]
        alt = float(claimed_raw.replace(",", "")) \
            * _UNITS[other.lower()]
        if abs(alt - expected) <= _tolerance(
                claimed_raw, _UNITS[other.lower()],
                expected, approx):
            detail += (
                f" -- the claimed number is right in "
                f"{other}, not {unit}: decimal units are "
                f"powers of 1000 and binary units powers "
                f"of 1024, so the two differ by more "
                f"than rounding at this size")
    return [_issue(kind, claim, detail)]


def _inputs(sentence, claim):
    """(values, error): stated inputs, batch defaulting 1.

    values is None only via error; missing inputs stay
    absent for the caller to require.
    """
    values = {}
    for field, pattern in _FIELD_RES.items():
        value = _value(pattern, sentence)
        if value is not None:
            values[field] = value
    if "bytes_per_element" not in values:
        for pattern, size in _PRECISION_RES:
            if pattern.search(sentence):
                values["bytes_per_element"] = size
                break
    for field in _WHOLE_FIELDS:
        value = values.get(field)
        if value is not None and (
                value <= 0 or value != int(value)):
            return None, [_issue(
                "invalid_configuration", claim,
                f"KV-cache {field} {_fmt(value)} is not "
                f"a positive whole number: layers, heads, "
                f"head dimensions, sequence lengths and "
                f"batches come in whole units, so no "
                f"cache exists for it")]
    size = values.get("bytes_per_element")
    if size is not None and size <= 0:
        return None, [_issue(
            "invalid_configuration", claim,
            f"KV-cache bytes per element {_fmt(size)} is "
            f"not positive: every stored key and value "
            f"element occupies some storage")]
    values.setdefault("batch", 1.0)
    return values, None


def _require(values, fields):
    return all(field in values for field in fields)


def _traps(values, expected, *, layers=None, seq=None):
    """Named wrong values, in bytes, for one claim."""
    traps = [
        (expected / 2,
         "half the cache, the keys only -- every layer "
         "stores a value beside each key, so the factor "
         "2 for K and V is not optional"),
        (expected * 8,
         "eight times the cache, the bit width counted "
         "as bytes -- fp16 is 16 bits, which is 2 bytes "
         "per element, not 16"),
    ]
    query = values.get("query_heads")
    if query and query != values["kv_heads"]:
        traps.append((
            expected * query / values["kv_heads"],
            "sized with the query heads -- under "
            "grouped-query attention several query heads "
            "share one kv head, and the cache stores "
            "only the kv heads"))
    if values["bytes_per_element"] != 1:
        traps.append((
            expected / values["bytes_per_element"],
            "the element count, bytes per element "
            "forgotten -- each stored element takes "
            f"{_fmt(values['bytes_per_element'])} bytes "
            "at the stated precision"))
    if values["batch"] > 1:
        traps.append((
            expected / values["batch"],
            "one sequence's cache, the batch forgotten "
            "-- every sequence in the batch carries its "
            "own keys and values"))
    if layers:
        traps.append((
            expected / layers,
            "one layer's cache -- every layer keeps its "
            "own keys and values for every token"))
    if seq:
        traps.append((
            expected / seq,
            "one token's cache, the sequence length "
            "forgotten -- the cache grows with every "
            "token in the context"))
    return traps


def _workings(values, *, layers=True, seq=True):
    parts = ["2"]
    names = ["2 (K and V)"]
    if layers:
        parts.append(_fmt(values["layers"]))
        names.append("layers")
    parts += [_fmt(values["kv_heads"]),
              _fmt(values["head_dim"])]
    names += ["kv_heads", "head_dim"]
    if seq:
        parts.append(_fmt(values["seq_len"]))
        names.append("seq_len")
    parts += [_fmt(values["batch"]),
              _fmt(values["bytes_per_element"])]
    names += ["batch", "bytes_per_element"]
    return (" * ".join(names) + " = "
            + " * ".join(parts))


def _check_total(sentence, claimed_raw, unit, claim,
                 approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _require(values, ("layers", "kv_heads",
                             "head_dim", "seq_len",
                             "bytes_per_element")):
        return []
    expected = (2 * values["layers"] * values["kv_heads"]
                * values["head_dim"] * values["seq_len"]
                * values["batch"]
                * values["bytes_per_element"])
    return _verdict(
        "wrong_kv_cache_size", "KV cache size",
        claimed_raw, unit, claim, approx, expected,
        _workings(values),
        _traps(values, expected, layers=values["layers"],
               seq=values["seq_len"]))


def _check_per_token(sentence, claimed_raw, unit, claim,
                     approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _require(values, ("layers", "kv_heads",
                             "head_dim",
                             "bytes_per_element")):
        return []
    expected = (2 * values["layers"] * values["kv_heads"]
                * values["head_dim"] * values["batch"]
                * values["bytes_per_element"])
    traps = _traps(values, expected,
                   layers=values["layers"])
    if "seq_len" in values:
        traps.append((
            expected * values["seq_len"],
            "the whole sequence's cache -- per token "
            "divides the sequence length back out"))
    return _verdict(
        "wrong_per_token_size", "KV cache per token",
        claimed_raw, unit, claim, approx, expected,
        _workings(values, seq=False), traps)


def _check_per_layer(sentence, claimed_raw, unit, claim,
                     approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _require(values, ("kv_heads", "head_dim",
                             "seq_len",
                             "bytes_per_element")):
        return []
    expected = (2 * values["kv_heads"]
                * values["head_dim"] * values["seq_len"]
                * values["batch"]
                * values["bytes_per_element"])
    traps = _traps(values, expected, seq=values["seq_len"])
    if "layers" in values:
        traps.append((
            expected * values["layers"],
            "the whole model's cache -- per layer is "
            "one layer's share of it"))
    return _verdict(
        "wrong_per_layer_size", "KV cache per layer",
        claimed_raw, unit, claim, approx, expected,
        _workings(values, layers=False), traps)


_CHECKS = (
    (_PER_TOKEN_RE, _check_per_token),
    (_PER_LAYER_RE, _check_per_layer),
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
            # A per-token/per-layer claim also contains
            # the total claim's wording; count it once.
            if any(match.start() < end
                   and start < match.end()
                   for start, end in claimed_spans):
                continue
            groups = match.groups()
            pairs = [(groups[i], groups[i + 1])
                     for i in range(0, len(groups) - 1, 2)
                     if groups[i] is not None]
            if not pairs:
                continue
            claimed_spans.append(match.span())
            claimed, unit = pairs[0]
            results.extend(check(
                sentence, claimed, unit, claim, approx))
    return results


def extract_kv_cache(content: str) -> list[dict]:
    """Stated KV-cache claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step KV-cache issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_kv_cache(step.content)
        results.append({
            "step": step,
            "kv_cache_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def kv_cache(traces, *, agent_name: str | None = None,
             tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated KV-cache maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in KV_CACHE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "kv_cache_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["kv_cache_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["kv_cache_claims_checked"] += checked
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
                "kv_cache_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong KV-cache
                # maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["kv_cache_claims_checked"]
        by_agent.append({**agent, "kv_cache_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["kv_cache_error_rate"] is None,
        -(a["kv_cache_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_kv_cache_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_kv_cache_claims": steps_with_claims,
        "kv_cache_claims_checked": claims_checked,
        "kv_cache_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "kv_cache_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated KV-cache claims in output steps are "
            "recomputed from the layers, kv heads, head "
            "dimension, sequence length, batch and "
            "precision stated with them: total = 2 * "
            "layers * kv_heads * head_dim * seq_len * "
            "batch * bytes_per_element, the 2 because "
            "every layer stores a key and a value per "
            "token -- so 32 layers, 8 kv heads, head "
            "dimension 128, sequence length 4096 in fp16 "
            "is 536,870,912 bytes (0.5 GiB), not "
            "268,435,456 (keys only). Query heads under "
            "grouped-query attention, bits counted as "
            "bytes, a forgotten batch and decimal/binary "
            "unit confusion are named. The judge checks "
            "that numbers appear in evidence, never sizes "
            "a cache, so wrong KV-cache maths passes "
            "judging whenever its numbers are grounded "
            "-- judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
