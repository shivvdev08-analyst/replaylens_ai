"""Quantization audit: grounded, wrong quantized-size maths.

The judge checks whether an answer's numbers appear in the
evidence. It never sizes a quantized model. So "a 7 billion
parameter model quantized to int4 has a model size of 28 GB"
passes judging whenever those numbers are grounded -- even
though int4 is 4 bits, half a byte, so the weights take
7,000,000,000 * 4 / 8 = 3,500,000,000 bytes (3.5 GB): 28 GB
counts the bit width as bytes. The same gap covers quoting
the fp16 size as the quantized size (no compression applied),
calling fp16-to-int4 an 8x compression (it is 16/4 = 4x),
calling it a 25% saving (25% is what remains; the saving is
75%), forgetting the per-group scale overhead, and quoting a
binary size in decimal units (3.5 GiB is not 3.5 GB).

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence
(only sentences in a quantization context):

- ``wrong_quantized_size`` -- parameters * bits / 8.
  Parameter counts may be plain or scaled ("7 billion
  parameters", "7B params"); bit width from int4/nf4 (4),
  int8/fp8 (8), fp16/bf16 (16), fp32 (32) or an explicit
  "N-bit" / bits-per-weight. Bits counted as bytes, the
  uncompressed (original-precision) size, one byte per
  parameter and decimal/binary unit confusion are named.
  Claimed sizes may use bytes, KB/MB/GB/TB (powers of 1000)
  or KiB/MiB/GiB/TiB (powers of 1024); a bare number is
  read as bytes.
- ``wrong_compression_ratio`` -- original_bits / target_bits,
  stated as a ratio/factor or "N times smaller". The
  inverted ratio and the bit-width difference (16 - 4 = 12,
  not 12x) are named.
- ``wrong_size_saving`` -- (1 - target/original) * 100
  percent. The remaining share named as the saving is
  called out.
- ``wrong_group_count`` -- parameters / group_size, rounded
  up: a partial final group still carries its own scale.
- ``wrong_scale_overhead`` -- groups * scale bytes, with the
  scale size stated (an fp16 scale is 2 bytes).
- ``wrong_total_size`` -- quantized size plus scale overhead
  when a total "including scales/overhead" is claimed; the
  overhead-forgotten value is named.
- ``invalid_configuration`` -- a non-positive parameter
  count, bit width or group size, a non-integer group size,
  or a bit width over 64.

Original and target precision are read from "from fp16 to
int4" / "from 16-bit to 4-bit" phrasing, or an explicitly
original/baseline precision beside the target; a lone
precision is the target for size claims, and ratio/saving
claims are not recomputed without both sides.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``quantization_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed, for dense weight
storage. Embeddings or layers kept in higher precision,
zero-points beside the scales, activation/KV-cache memory,
sparse or mixed-precision layouts, file-format metadata,
unit abbreviations read case-insensitively (so Gb is read
as GB, not gigabits) and spelled-out numbers are not
parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _COUNTERPART, _UNITS, _human, _tolerance
from .models import StepType

QUANTIZATION_KINDS = (
    "wrong_quantized_size",
    "wrong_compression_ratio",
    "wrong_size_saving",
    "wrong_group_count",
    "wrong_scale_overhead",
    "wrong_total_size",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:quantis\w*|quantiz\w*|int4|nf4|gptq|awq)\b",
    re.IGNORECASE)

_UNIT = (
    r"((?:kibibytes?|mebibytes?|gibibytes?|tebibytes?|"
    r"kilobytes?|megabytes?|gigabytes?|terabytes?|"
    r"kib|mib|gib|tib|kb|mb|gb|tb|bytes?|bits?|b)\b)")
_CONN_OF = r"\s*(?:is|are|=|:|of|equals?)\s*"
_SIZE_CLAIM = _CONN_OF + _APPROX + rf"({_NUM})\s*{_UNIT}?"
_TOTAL_RE = re.compile(
    r"\btotal\s+(?:model\s+|weights?\s+)?"
    r"(?:size|memory|footprint)\b[^0-9]{0,40}?"
    r"including\s+(?:the\s+)?(?:scales?|overhead)\b"
    + _SIZE_CLAIM
    + r"|\bincluding\s+(?:the\s+)?(?:scales?|overhead)\b"
    r"[^0-9]{0,40}?\btotal\s+(?:model\s+|weights?\s+)?"
    r"(?:size|memory|footprint)\b" + _SIZE_CLAIM,
    re.IGNORECASE)
_SIZE_RE = re.compile(
    r"\b(?:quantized\s+|quantised\s+)?"
    r"(?:model|weights?|checkpoint)\s+"
    r"(?:size|memory|footprint)" + _SIZE_CLAIM
    + r"|\b(?:quantized\s+|quantised\s+)?"
    r"(?:model|weights?)\s+"
    r"(?:needs?|uses?|takes?|requires?)\s*"
    + _APPROX + rf"({_NUM})\s*{_UNIT}\b"
    + r"|\b(?:needs?|uses?|takes?|requires?)\s*"
    + _APPROX + rf"({_NUM})\s*{_UNIT}\b"
    + r"|\bmemory\s+(?:needed|required|footprint)"
    + _SIZE_CLAIM,
    re.IGNORECASE)
_GROUPS_RE = re.compile(
    r"\b(?:number\s+of\s+groups|group\s+count|groups)"
    + _CONN + _APPROX + rf"({_NUM})\b"
    + rf"|\b(?:has|have|gives?|yields?)\s+"
    + _APPROX + rf"({_NUM})\s+groups\b",
    re.IGNORECASE)
_OVERHEAD_RE = re.compile(
    r"\b(?:scale\s+)?overhead" + _SIZE_CLAIM
    + r"|\bscales?\s+(?:take|takes|add|adds|use|uses)\s*"
    + _APPROX + rf"({_NUM})\s*{_UNIT}?",
    re.IGNORECASE)
_RATIO_RE = re.compile(
    r"\bcompression\s+(?:ratio|factor)" + _CONN_OF + _APPROX
    + rf"({_NUM})\s*(?::\s*1|x|times)?\b"
    + rf"|\b({_NUM})\s*(?:x|times)\s+smaller\b"
    + r"|\bshrinks?\s+by\s+a\s+factor\s+of\s*"
    + _APPROX + rf"({_NUM})\b"
    + rf"|\b({_NUM})\s*:\s*1\s+compression\b",
    re.IGNORECASE)
_SAVING_RE = re.compile(
    r"\b(?:size\s+)?(?:reduction|saving)" + _CONN + _APPROX
    + rf"({_NUM})\s*%"
    + rf"|\b(?:saves?|saving)\s+(?:of\s+)?{_APPROX}"
    + rf"({_NUM})\s*%"
    + rf"|\b({_NUM})\s*%\s+smaller\b"
    + r"|\breduces?\b[^0-9%]{0,30}?\bby\s*"
    + _APPROX + rf"({_NUM})\s*%",
    re.IGNORECASE)

_SCALES = {"thousand": 1e3, "million": 1e6,
           "billion": 1e9, "trillion": 1e12,
           "k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}
_PARAMS_RES = (
    re.compile(
        rf"(?<![\w.])({_NUM})\s*[- ]?\s*"
        r"(thousand|million|billion|trillion)\s*[- ]?\s*"
        r"(?:parameters?|params?|weights?)\b",
        re.IGNORECASE),
    re.compile(
        rf"(?<![\w.])({_NUM})\s*([kKmMbBtT])\s*[- ]\s*"
        r"(?:parameters?|params?)\b|\b"
        rf"(?<![\w.])({_NUM})\s*([kKmMbBtT])\s+"
        r"(?:parameters?|params?)\b",
        re.IGNORECASE),
    re.compile(
        rf"\b(?:parameter\s+count|parameters?|params?)"
        rf"\s*(?:is|=|:)\s*({_NUM})\s*"
        r"(thousand|million|billion|trillion)?\b",
        re.IGNORECASE),
    re.compile(
        rf"(?<![\w.])({_NUM})\s+(?:parameters?|params?)\b",
        re.IGNORECASE),
)
_PRECISIONS = (
    (r"fp64|float64", 64.0),
    (r"fp32|float32", 32.0),
    (r"fp16|bf16|bfloat16|float16", 16.0),
    (r"int8|fp8|float8", 8.0),
    (r"int4|nf4|fp4|float4", 4.0),
    (r"int2", 2.0),
)
_PRECISION = (
    r"(?:fp64|float64|fp32|float32|fp16|bf16|bfloat16|"
    r"float16|int8|fp8|float8|int4|nf4|fp4|float4|int2|"
    rf"{_NUM}[-\s]bits?)")
_FROM_TO_RE = re.compile(
    rf"\bfrom\s+({_PRECISION})\s+to\s+({_PRECISION})\b",
    re.IGNORECASE)
_ORIGINAL_RE = re.compile(
    rf"\b(?:original|baseline|unquantized|unquantised|"
    rf"full[-\s]precision)\s+(?:precision\s+)?"
    rf"({_PRECISION})\b"
    rf"|\b({_PRECISION})\s+(?:original|baseline)\b",
    re.IGNORECASE)
_TARGET_RE = re.compile(
    rf"\b(?:quantis\w*|quantiz\w*)\s+(?:\w+\s+){{0,3}}?to\s+"
    rf"({_PRECISION})\b"
    rf"|\bto\s+({_PRECISION})\b",
    re.IGNORECASE)
_BITS_RE = re.compile(
    rf"\bbits\s+per\s+(?:weight|parameter)"
    rf"\s*(?:is|=|:)?\s*({_NUM})"
    rf"|\b({_NUM})[-\s]bits?\b"
    rf"|\b({_NUM})\s+bits\s+per\s+(?:weight|parameter)\b",
    re.IGNORECASE)
_GROUP_SIZE_RE = re.compile(
    rf"\bgroup[_\s]size\s*(?:is|=|:)?\s*({_NUM})"
    rf"|\bgroups?\s+of\s+({_NUM})\b",
    re.IGNORECASE)
_SCALE_BYTES_RES = (
    re.compile(
        rf"\bscale\s+(?:size\s+)?(?:is|=|:)\s*({_NUM})"
        r"\s*bytes?\b"
        rf"|\b({_NUM})[-\s]byte\s+scales?\b",
        re.IGNORECASE),
    re.compile(
        r"\b(fp16|bf16|bfloat16|float16|fp32|float32|"
        r"int8|fp8)\s+scales?\b", re.IGNORECASE),
)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _precision_bits(text):
    text = text.lower()
    for pattern, bits in _PRECISIONS:
        if re.fullmatch(pattern, text):
            return bits
    match = re.fullmatch(rf"({_NUM})[-\s]bits?", text)
    return _num(match.group(1)) if match else None


def _params(sentence):
    for pattern in _PARAMS_RES:
        match = pattern.search(sentence)
        if not match:
            continue
        groups = [g for g in match.groups()
                  if g is not None]
        value = _num(groups[0])
        if len(groups) > 1:
            value *= _SCALES[groups[1].lower()]
        return value
    return None


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {}
    params = _params(sentence)
    if params is not None:
        values["params"] = params
    pair = _FROM_TO_RE.search(sentence)
    if pair:
        values["original_bits"] = _precision_bits(
            pair.group(1))
        values["bits"] = _precision_bits(pair.group(2))
    else:
        original = _ORIGINAL_RE.search(sentence)
        if original:
            values["original_bits"] = _precision_bits(
                next(g for g in original.groups()
                     if g is not None))
        target = _TARGET_RE.search(sentence)
        if target:
            values["bits"] = _precision_bits(
                next(g for g in target.groups()
                     if g is not None))
        if "bits" not in values:
            for pattern, bits in _PRECISIONS:
                if re.search(rf"\b(?:{pattern})\b",
                             sentence, re.IGNORECASE):
                    if bits != values.get("original_bits"):
                        values["bits"] = bits
                        break
        if "bits" not in values:
            match = _BITS_RE.search(sentence)
            if match:
                values["bits"] = _num(next(
                    g for g in match.groups()
                    if g is not None))
    match = _GROUP_SIZE_RE.search(sentence)
    if match:
        values["group_size"] = _num(next(
            g for g in match.groups() if g is not None))
    for pattern in _SCALE_BYTES_RES:
        match = pattern.search(sentence)
        if match:
            group = next(g for g in match.groups()
                         if g is not None)
            bits = _precision_bits(group)
            values["scale_bytes"] = (
                bits / 8 if bits is not None
                else _num(group))
            break

    checks = (
        ("params", values.get("params"),
         "a parameter count"),
        ("bits", values.get("bits"), "a bit width"),
        ("original_bits", values.get("original_bits"),
         "an original bit width"),
        ("group_size", values.get("group_size"),
         "a group size"))
    for _field, value, label in checks:
        if value is not None and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"Quantization {label} of {_fmt(value)} "
                f"is not positive: no quantized model "
                f"exists for it")]
    for field in ("bits", "original_bits"):
        value = values.get(field)
        if value is not None and value > 64:
            return None, [_issue(
                "invalid_configuration", claim,
                f"Quantization bit width {_fmt(value)} "
                f"exceeds 64: no standard weight format "
                f"is wider than fp64, so this is a size "
                f"or a count, not a precision")]
    group = values.get("group_size")
    if group is not None and group != int(group):
        return None, [_issue(
            "invalid_configuration", claim,
            f"Quantization group size {_fmt(group)} is "
            f"not a whole number: a group holds whole "
            f"weights sharing one scale")]
    return values, None


def _size_verdict(kind, label, claimed_raw, unit, claim,
                  approx, expected, workings, traps):
    factor = _UNITS[unit.lower()] if unit else 1.0
    claimed = _num(claimed_raw) * factor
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
        alt = _num(claimed_raw) * _UNITS[other.lower()]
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


def _plain_verdict(kind, label, claimed_raw, claim, approx,
                   expected, workings, traps):
    claimed = _num(claimed_raw)
    tolerance = _tolerance(claimed_raw, 1.0, expected,
                           approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            detail += f" -- the claimed value is {description}"
            break
    return [_issue(kind, claim, detail)]


def _groups(values):
    return math.ceil(
        values["params"] / values["group_size"])


def _check_size(sentence, claimed_raw, unit, claim, approx,
                *, total=False):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "params" not in values or "bits" not in values:
        return []
    params, bits = values["params"], values["bits"]
    expected = params * bits / 8
    workings = (f"parameters * bits / 8 = "
                f"{_fmt(params)} * {_fmt(bits)} / 8")
    traps = [
        (params * bits,
         "the bit width counted as bytes -- "
         f"{_fmt(bits)}-bit weights take "
         f"{_fmt(bits / 8)} bytes each, not "
         f"{_fmt(bits)}, so divide by 8"),
        (params,
         "one byte per parameter, the int8 size -- "
         f"at {_fmt(bits)} bits each weight takes "
         f"{_fmt(bits / 8)} bytes"),
    ]
    original = values.get("original_bits")
    if original and original != bits:
        traps.append((
            params * original / 8,
            "the uncompressed size at the original "
            f"{_fmt(original)}-bit precision -- "
            "quantization was never applied to it"))
    elif bits != 16:
        traps.append((
            params * 2,
            "the fp16 size, no compression applied -- "
            f"quantized to {_fmt(bits)} bits the "
            "weights shrink below two bytes each"))
    if total:
        if "group_size" not in values \
                or "scale_bytes" not in values:
            return []
        overhead = _groups(values) * values["scale_bytes"]
        traps.append((
            expected,
            "the weights alone, scale overhead "
            "forgotten -- every group carries its own "
            "scale beside the quantized weights"))
        expected += overhead
        workings += (f" + {_fmt(_groups(values))} groups "
                     f"* {_fmt(values['scale_bytes'])} "
                     f"scale bytes")
        return _size_verdict(
            "wrong_total_size",
            "Total quantized size including scales",
            claimed_raw, unit, claim, approx, expected,
            workings, traps)
    return _size_verdict(
        "wrong_quantized_size", "Quantized model size",
        claimed_raw, unit, claim, approx, expected,
        workings, traps)


def _check_ratio(sentence, claimed_raw, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "bits" not in values \
            or "original_bits" not in values:
        return []
    original, bits = values["original_bits"], values["bits"]
    expected = original / bits
    traps = [
        (bits / original,
         "the inverted ratio, target over original -- "
         "compression divides the original width by "
         "the target width"),
        (original - bits,
         "the bit-width difference -- widths subtract "
         "in bits, but sizes scale by their ratio"),
    ]
    return _plain_verdict(
        "wrong_compression_ratio", "Compression ratio",
        claimed_raw, claim, approx, expected,
        f"original_bits / target_bits = "
        f"{_fmt(original)} / {_fmt(bits)}", traps)


def _check_saving(sentence, claimed_raw, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "bits" not in values \
            or "original_bits" not in values:
        return []
    original, bits = values["original_bits"], values["bits"]
    expected = (1 - bits / original) * 100
    traps = [
        (bits / original * 100,
         "the share that remains, not the saving -- "
         "the saving is what is left after removing "
         "the remaining share from 100%"),
    ]
    return _plain_verdict(
        "wrong_size_saving", "Size saving (percent)",
        claimed_raw, claim, approx, expected,
        f"(1 - target/original) * 100 = (1 - "
        f"{_fmt(bits)}/{_fmt(original)}) * 100", traps)


def _check_groups(sentence, claimed_raw, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "params" not in values \
            or "group_size" not in values:
        return []
    expected = float(_groups(values))
    traps = [
        (values["params"] / values["group_size"],
         "the unrounded quotient -- a partial final "
         "group still carries its own scale, so the "
         "group count rounds up"),
        (values["group_size"],
         "the group size itself, not the number of "
         "groups it divides the weights into"),
    ]
    return _plain_verdict(
        "wrong_group_count", "Number of groups",
        claimed_raw, claim, approx, expected,
        f"ceil(parameters / group_size) = ceil("
        f"{_fmt(values['params'])} / "
        f"{_fmt(values['group_size'])})", traps)


def _check_overhead(sentence, claimed_raw, unit, claim,
                    approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "params" not in values \
            or "group_size" not in values \
            or "scale_bytes" not in values:
        return []
    groups = _groups(values)
    expected = groups * values["scale_bytes"]
    traps = [
        (float(groups),
         "one byte per scale -- the stated scale "
         f"takes {_fmt(values['scale_bytes'])} bytes, "
         "so the group count is not the overhead"),
        (expected * 8,
         "the overhead in bits counted as bytes -- "
         "divide by 8"),
    ]
    return _size_verdict(
        "wrong_scale_overhead", "Scale overhead",
        claimed_raw, unit, claim, approx, expected,
        f"groups * scale_bytes = {_fmt(groups)} * "
        f"{_fmt(values['scale_bytes'])}", traps)


_CHECKS = (
    (_TOTAL_RE, lambda s, c, u, cl, a: _check_size(
        s, c, u, cl, a, total=True)),
    (_OVERHEAD_RE, _check_overhead),
    (_SIZE_RE, _check_size),
    (_GROUPS_RE, lambda s, c, u, cl, a: _check_groups(s, c, cl, a)),
    (_RATIO_RE, lambda s, c, u, cl, a: _check_ratio(
        s, c, cl, a)),
    (_SAVING_RE, lambda s, c, u, cl, a: _check_saving(
        s, c, cl, a)),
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
            # A total/overhead claim also contains the
            # plain size claim's wording; count it once.
            if any(match.start() < end
                   and start < match.end()
                   for start, end in claimed_spans):
                continue
            groups = match.groups()
            pairs = [(groups[i], groups[i + 1])
                     if i + 1 < len(groups)
                     else (groups[i], None)
                     for i in range(len(groups))
                     if groups[i] is not None]
            if not pairs:
                continue
            claimed_spans.append(match.span())
            claimed, unit = pairs[0]
            results.extend(check(
                sentence, claimed, unit, claim, approx))
    return results


def extract_quantization(content: str) -> list[dict]:
    """Stated quantization claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step quantization issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_quantization(step.content)
        results.append({
            "step": step,
            "quantization_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def quantization(traces, *, agent_name: str | None = None,
                 tag: str | None = None,
                 limit: int = 10) -> dict:
    """Audit output steps for wrong stated quantization maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in QUANTIZATION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "quantization_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["quantization_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["quantization_claims_checked"] += checked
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
                "quantization_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong quantization
                # maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["quantization_claims_checked"]
        by_agent.append({**agent, "quantization_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["quantization_error_rate"] is None,
        -(a["quantization_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_quantization_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_quantization_claims": steps_with_claims,
        "quantization_claims_checked": claims_checked,
        "quantization_claims_correct": (
            claims_checked - total_errors),
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "quantization_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated quantization claims in output steps "
            "are recomputed from the parameter count and "
            "precision stated with them: quantized size "
            "= parameters * bits / 8 -- so a 7 billion "
            "parameter model at int4 is 3,500,000,000 "
            "bytes (3.5 GB), not 28 GB (bit width counted "
            "as bytes) and not 14 GB (the fp16 size). "
            "Compression ratio is original/target bits "
            "(fp16 to int4 is 4x, not 8x or 12x) and the "
            "saving is 75%, not the 25% that remains; "
            "group counts round up and scale overhead is "
            "groups * scale bytes. The judge checks that "
            "numbers appear in evidence, never sizes a "
            "quantized model, so wrong quantization "
            "maths passes judging whenever its numbers "
            "are grounded -- judge_passed=true on a worst "
            "step is exactly that case. Correct claims "
            "are counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
