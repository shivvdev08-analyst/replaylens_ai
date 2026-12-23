"""Training-memory audit: grounded, wrong memory maths.

The judge checks whether an answer's numbers appear in the
evidence. It never sizes training. So "training a 7 billion
parameter model with Adam in mixed precision needs 14 GB"
passes judging whenever 14 GB is grounded -- even though
14 GB is the fp16 weights alone. Mixed-precision Adam
training holds, per parameter, fp16 weights (2 bytes),
fp16 gradients (2), fp32 master weights (4) and Adam's
fp32 first and second moments (4 + 4): 16 bytes per
parameter, so 7 billion parameters need at least
112,000,000,000 bytes (112 GB) before activations. The
same gap covers forgetting the optimizer states, forgetting
the master weights, counting Adam's states in fp16, quoting
bits as bytes, and sizing the largest trainable model from
the weights alone.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence
(only sentences in a training-memory context -- training
memory, optimizer/master weights, mixed precision, bytes
per parameter, Adam/SGD -- so inference and quantization
sizes, covered elsewhere, are not flagged here):

- ``wrong_total_training_memory`` -- parameters *
  bytes-per-parameter for the stated setup: Adam (mixed
  precision 2+2+4+8, fp32 4+4+8) 16, 8-bit Adam 10,
  SGD with momentum (2+2+4+4 / 4+4+4) 12, plain SGD
  (2+2+4 / 4+4) 8. An explicitly stated bytes-per-parameter
  is used when no optimizer is named; with neither, the
  total is not guessed at. Weights-only, optimizer-states-
  forgotten, master-weights-forgotten / Adam-states-in-fp16
  and bits-vs-bytes values are named.
- ``wrong_bytes_per_parameter`` -- the same per-parameter
  total stated directly ("16 bytes per parameter"; bits
  per parameter are converted, so 128 bits is right and
  16 bits is the bits-vs-bytes trap).
- ``wrong_optimizer_state_memory`` -- parameters * state
  bytes: Adam m+v in fp32 is 8 bytes per parameter, 8-bit
  Adam 2, SGD momentum 4, plain SGD 0. One moment only /
  states counted in fp16 is named.
- ``wrong_component_memory`` -- master weights (fp32,
  4 bytes per parameter, mixed precision only), gradients
  and weights at the stated precision.
- ``wrong_max_parameters`` -- floor(memory budget /
  bytes-per-parameter): an 80 GB budget trains at most
  5 billion parameters with mixed-precision Adam, not
  10 billion (optimizer states forgotten).
- ``invalid_configuration`` -- a non-positive parameter
  count, memory budget or bytes-per-parameter.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``training_memory_error_rate`` is null then).

Honest scope: the recomputed total is the static memory
(weights + gradients + master weights + optimizer states)
and therefore a lower bound -- activations, KV cache,
fragmentation and framework overhead only add to it. So a
total claim is flagged only when it falls below that lower
bound beyond tolerance (the dangerous understatement),
unless the claim is explicitly static / model-states /
excluding activations, when it is checked exactly; a
larger total may legitimately include activations and is
counted correct. Likewise a max-parameters claim is
flagged only when overstated, since activations shrink
what fits. Bytes-per-parameter, optimizer-state and
component claims are exact. Units follow the quantization
audit: GB is 1000**3 bytes, GiB is 1024**3, and a size
claim must carry a unit. ZeRO/FSDP sharding, gradient
checkpointing, offloading, sparse/LoRA training (only
adapter parameters carry optimizer states) and spelled-out
numbers are not parsed. "About" widens tolerance to 5%;
otherwise tolerance is half a unit of the last decimal
shown.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _COUNTERPART, _UNITS, _tolerance
from .models import StepType
from .quantization import _params

TRAINING_MEMORY_KINDS = (
    "wrong_total_training_memory",
    "wrong_bytes_per_parameter",
    "wrong_optimizer_state_memory",
    "wrong_component_memory",
    "wrong_max_parameters",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|equals?)\s*"
_CONN_OF = r"\s*(?:is|are|=|:|of|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:training\s+(?:memory|footprint)|"
    r"optimizer\s+states?|master\s+weights?|"
    r"mixed[-\s]precision|bytes?\s+(?:per|/)\s*parameter|"
    r"model\s+states?|adamw?|sgd|"
    r"train(?:ing)?\b[^.]{0,80}\b(?:memory|needs?|"
    r"requires?|gpu|vram))\b",
    re.IGNORECASE)
_EXACT_RE = re.compile(
    r"\b(?:static|model\s+states?|"
    r"excluding\s+activations?|without\s+activations?|"
    r"weights?\s*(?:and|\+)\s*(?:gradients?\s*(?:and|\+)\s*)?"
    r"optimizer)\b",
    re.IGNORECASE)

_UNIT = (
    r"((?:kibibytes?|mebibytes?|gibibytes?|tebibytes?|"
    r"kilobytes?|megabytes?|gigabytes?|terabytes?|"
    r"kib|mib|gib|tib|kb|mb|gb|tb|bytes?|bits?|b)\b)")
_SIZE = _APPROX + rf"({_NUM})\s*{_UNIT}"
_SCALE = (r"(?:\s*-?\s*(thousand|million|billion|trillion)"
          r"|\s*([kmbt])(?=[-\s]))?")
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9,
           "trillion": 1e12, "k": 1e3, "m": 1e6,
           "b": 1e9, "t": 1e12}

_MAX_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s*{_UNIT}\s*"
    r"(?:gpu|vram|memory|budget)?\b.{0,60}?"
    r"\bcan\s+(?:train|fit)\b.{0,40}?"
    + _APPROX + rf"({_NUM}){_SCALE}[-\s]+"
    r"(?:parameters?|params?)\b"
    r"|\b(?:maximum|largest|biggest|max)\s+"
    r"(?:model\s+size|parameter\s+count|model|parameters?)"
    r".{0,60}?" + _CONN_OF + _APPROX
    + rf"({_NUM}){_SCALE}\s*(?:parameters?|params?)?\b",
    re.IGNORECASE)
_BUDGET_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s*{_UNIT}\s*"
    r"(?:gpu|vram|memory|budget)\b"
    rf"|\b(?:gpu|vram|memory|budget)\s+(?:of\s+)?"
    rf"({_NUM})\s*{_UNIT}",
    re.IGNORECASE)
_COMPONENT_RE = re.compile(
    r"\b(master\s+weights?|optimizer\s+states?|"
    r"adam\s+states?|gradient\s+memory|gradients?|weights?)"
    r"(?:\s+(?:memory|size|footprint))?"
    r"(?:\s+(?:take|takes|need|needs|require|requires|"
    r"use|uses|add|adds)\s*|" + _CONN_OF + r")"
    + _SIZE,
    re.IGNORECASE)
_BPP_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s*(bytes?|bits?)\s*"
    r"(?:per|/)\s*(?:parameter|param)\b"
    rf"|\b(bytes?|bits?)\s+(?:per|/)\s*"
    r"(?:parameter|param)\b" + _CONN_OF + _APPROX
    + rf"({_NUM})\b",
    re.IGNORECASE)
_TOTAL_RE = re.compile(
    r"\b(?:total\s+)?(?:static\s+)?training\s+"
    r"(?:memory|footprint)(?:\s+(?:needed|required))?"
    r"(?:.{0,80}?)?" + _CONN + _SIZE
    + r"|\b(?:static\s+memory|model\s+states?)"
    r"(?:\s+(?:take|takes|need|needs|require|requires)\s*|"
    + _CONN_OF + r")" + _SIZE
    + r"|\bmemory\s+(?:needed|required)\b.{0,80}?"
    + _CONN + _SIZE
    + r"|\btraining\b.{0,120}?"
    r"\b(?:needs?|requires?|takes?|uses?)\s+" + _SIZE
    + r"|\bneeds?\s+" + _SIZE
    + r".{0,60}?\b(?:to\s+train|for\s+training)\b",
    re.IGNORECASE)

_MIXED_RE = re.compile(
    r"\b(?:mixed[-\s]precision|amp|fp16|bf16|bfloat16|"
    r"float16|half[-\s]precision)\b", re.IGNORECASE)
_FP32_RE = re.compile(
    r"\b(?:fp32|float32|single[-\s]precision|"
    r"full[-\s]precision)\b", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _human(size: float) -> str:
    # Decimal units, matching the quantization audit:
    # GB is 1000**3 bytes, not 1024**3.
    for unit, factor in (("TB", 1000.0 ** 4),
                         ("GB", 1000.0 ** 3),
                         ("MB", 1000.0 ** 2),
                         ("KB", 1000.0)):
        if abs(size) >= factor:
            return f"{size / factor:,.6g} {unit}"
    return f"{_fmt(size)} bytes"


def _setup(sentence):
    """Stated optimizer/precision, or None fields.

    Total bytes per parameter depends only on the
    optimizer in the supported setups (mixed precision
    swaps fp32 weights/gradients for fp16 copies plus an
    fp32 master copy, which sums the same); the component
    split does depend on precision.
    """
    low = sentence.lower()
    optimizer = state = total = None
    if re.search(r"8[-\s]bit\s+(?:paged\s+)?adam|"
                 r"adamw?\s+8[-\s]bit|paged\s+adam", low):
        optimizer, state, total = "8-bit Adam", 2.0, 10.0
    elif re.search(r"\badamw?\b", low):
        optimizer, state, total = "Adam", 8.0, 16.0
    elif re.search(r"\bsgd\b.{0,30}\bmomentum\b|"
                   r"\bmomentum\b.{0,30}\bsgd\b", low):
        optimizer, state, total = (
            "SGD with momentum", 4.0, 12.0)
    elif re.search(r"\bsgd\b", low):
        optimizer, state, total = "plain SGD", 0.0, 8.0
    mixed = bool(_MIXED_RE.search(sentence))
    fp32 = bool(_FP32_RE.search(sentence)) and not mixed
    weights = 2.0 if mixed else 4.0 if fp32 else None
    return {
        "optimizer": optimizer, "state_bpp": state,
        "total_bpp": total, "mixed": mixed, "fp32": fp32,
        "weights_bpp": weights, "grad_bpp": weights,
        "master_bpp": 4.0 if mixed else None,
    }


def _breakdown(setup):
    if setup["mixed"]:
        parts = "fp16 weights 2 + fp16 gradients 2 + " \
                "fp32 master weights 4"
    elif setup["fp32"]:
        parts = "fp32 weights 4 + fp32 gradients 4"
    else:
        parts = "weights + gradients + master weights"
    state = setup["state_bpp"]
    if setup["optimizer"] == "Adam":
        parts += " + Adam m 4 + Adam v 4"
    elif state:
        parts += (f" + {setup['optimizer']} states "
                  f"{_fmt(state)}")
    return parts


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {"setup": _setup(sentence)}
    params = _params(sentence)
    if params is not None:
        values["params"] = params
    match = _BPP_RE.search(sentence)
    if match:
        groups = match.groups()
        if groups[0] is not None:
            raw, unit = groups[0], groups[1]
        else:
            raw, unit = groups[3], groups[2]
        bpp = _num(raw) / (8 if unit.lower().startswith(
            "bit") else 1)
        values["stated_bpp"] = bpp
    for field, label in (("params", "Parameter count"),
                         ("stated_bpp",
                          "Bytes per parameter")):
        value = values.get(field)
        if value is not None and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"{label} of {_fmt(value)} is not "
                f"positive: no such training run exists")]
    return values, None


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


def _size_verdict(kind, label, claimed_raw, unit, claim,
                  approx, expected, workings, traps,
                  mode="exact"):
    factor = _UNITS[unit.lower()] if unit else 1.0
    claimed = _num(claimed_raw) * factor
    tolerance = _tolerance(claimed_raw, factor, expected,
                           approx)
    if mode == "lower":
        correct = claimed >= expected - tolerance
    else:
        correct = abs(claimed - expected) <= tolerance
    if correct:
        return [{"kind": None, "claim": claim}]
    lead = (f"{label} is at least {_fmt(expected)} bytes "
            f"({_human(expected)})" if mode == "lower"
            else f"{label} is {_fmt(expected)} bytes "
                 f"({_human(expected)})")
    detail = (f"{lead}, not {_fmt(claimed)} bytes "
              f"({workings})")
    detail += _trap_text(claimed, tolerance, expected,
                         traps)
    if "--" not in detail and unit \
            and unit.lower() in _COUNTERPART:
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
    if mode == "lower":
        detail += ("; activations and overhead are "
                   "excluded, so the real total is "
                   "higher still")
    return [_issue(kind, claim, detail)]


def _plain_verdict(kind, label, claimed_raw, factor, claim,
                   approx, expected, workings, traps,
                   mode="exact", fmt=_fmt):
    claimed = _num(claimed_raw) * factor
    tolerance = _tolerance(claimed_raw, factor, expected,
                           approx)
    if mode == "upper":
        correct = claimed <= expected + tolerance
    else:
        correct = abs(claimed - expected) <= tolerance
    if correct:
        return [{"kind": None, "claim": claim}]
    lead = (f"{label} is at most {fmt(expected)}"
            if mode == "upper"
            else f"{label} is {fmt(expected)}")
    detail = (f"{lead}, not {fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance, expected,
                         traps)
    return [_issue(kind, claim, detail)]


def _total_bpp(values):
    """(bytes/param, workings) or (None, None)."""
    setup = values["setup"]
    if setup["total_bpp"] is not None:
        return setup["total_bpp"], (
            f"{_fmt(setup['total_bpp'])} bytes per "
            f"parameter for {setup['optimizer']} "
            f"({_breakdown(setup)})")
    if "stated_bpp" in values:
        return values["stated_bpp"], (
            f"the stated {_fmt(values['stated_bpp'])} "
            f"bytes per parameter")
    return None, None


def _check_total(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    groups = [g for g in match.groups() if g is not None]
    claimed_raw, unit = groups[-2], groups[-1]
    if "params" not in values:
        return []
    bpp, workings = _total_bpp(values)
    if bpp is None:
        return []
    n = values["params"]
    setup = values["setup"]
    expected = n * bpp
    traps = []
    if setup["weights_bpp"] is not None:
        traps.append((
            n * setup["weights_bpp"],
            "the weights alone -- training also holds "
            "gradients, master weights and optimizer "
            "states beside them"))
    else:
        traps += [
            (2 * n, "the fp16 weights alone -- training "
                    "also holds gradients, master "
                    "weights and optimizer states"),
            (4 * n, "the fp32 weights alone -- training "
                    "also holds gradients and optimizer "
                    "states beside them"),
        ]
    if setup["state_bpp"]:
        traps.append((
            n * (bpp - setup["state_bpp"]),
            "the total with the optimizer states "
            "forgotten -- they are resident for the "
            "whole run"))
    if setup["mixed"] and setup["optimizer"] == "Adam":
        traps.append((
            n * (bpp - 4),
            "the total with the fp32 master weights "
            "forgotten (equivalently, Adam's m and v "
            "counted in fp16 instead of fp32) -- mixed "
            "precision keeps both"))
    elif setup["mixed"]:
        traps.append((
            n * (bpp - 4),
            "the total with the fp32 master weights "
            "forgotten -- mixed precision keeps an "
            "fp32 copy beside the fp16 weights"))
    if setup["grad_bpp"] is not None:
        traps.append((
            n * (bpp - setup["grad_bpp"]),
            "the total with the gradients forgotten"))
    traps += [
        (expected / 8,
         "the bit count read as bytes -- divide bits "
         "by 8, or multiply bytes by 8 for bits"),
        (float(n),
         "one byte per parameter -- every component "
         "above is wider than a byte"),
    ]
    exact = bool(_EXACT_RE.search(sentence))
    return _size_verdict(
        "wrong_total_training_memory",
        "Static training memory" if exact
        else "Total training memory",
        claimed_raw, unit, claim, approx, expected,
        f"parameters * bytes per parameter = "
        f"{_fmt(n)} * {_fmt(bpp)}; {workings}",
        traps, mode="exact" if exact else "lower")


def _check_bpp(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    setup = values["setup"]
    if setup["total_bpp"] is None:
        return []
    groups = match.groups()
    if groups[0] is not None:
        claimed_raw, unit = groups[0], groups[1]
    else:
        claimed_raw, unit = groups[3], groups[2]
    factor = 1 / 8 if unit.lower().startswith("bit") else 1.0
    total = setup["total_bpp"]
    traps = []
    if setup["weights_bpp"] is not None:
        traps.append((
            setup["weights_bpp"],
            "the weights alone per parameter -- "
            "gradients, master weights and optimizer "
            "states are resident too"))
    if setup["state_bpp"]:
        traps.append((
            total - setup["state_bpp"],
            "the per-parameter total with the optimizer "
            "states forgotten"))
    if setup["mixed"]:
        traps.append((
            total - 4,
            "the per-parameter total with the fp32 "
            "master weights forgotten"
            + (" (equivalently Adam's m and v counted "
               "in fp16)" if setup["optimizer"] == "Adam"
               else "")))
    traps += [
        (setup["state_bpp"],
         "the optimizer states alone per parameter"),
        (total * 8,
         "the bit count per parameter read as bytes "
         "-- divide by 8"),
        (total / 8,
         "the byte count divided by 8 again -- bits "
         "convert to bytes once"),
    ]
    return _plain_verdict(
        "wrong_bytes_per_parameter",
        "Bytes per parameter", claimed_raw, factor,
        claim, approx, total,
        f"{setup['optimizer']}: {_breakdown(setup)}",
        traps)


def _check_component(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "params" not in values:
        return []
    setup = values["setup"]
    name = " ".join(match.group(1).lower().split())
    claimed_raw, unit = match.group(2), match.group(3)
    n = values["params"]
    if "optimizer" in name or name.startswith("adam"):
        if setup["state_bpp"] is None:
            return []
        bpp = setup["state_bpp"]
        kind = "wrong_optimizer_state_memory"
        label = "Optimizer-state memory"
        workings = (
            f"parameters * state bytes = {_fmt(n)} * "
            f"{_fmt(bpp)} ({setup['optimizer']} states)")
        traps = []
        if setup["optimizer"] == "Adam":
            traps.append((
                4 * n,
                "one Adam moment only, or both moments "
                "counted in fp16 -- m and v are each "
                "fp32, 4 bytes per parameter apiece"))
        traps += [
            (n * bpp / 8,
             "the bit count read as bytes -- divide "
             "bits by 8"),
            (n * setup["total_bpp"],
             "the whole static training memory, not "
             "the optimizer states alone"),
        ]
    else:
        if name.startswith("master"):
            bpp, label = setup["master_bpp"], \
                "Master-weights memory"
        elif name.startswith("gradient"):
            bpp, label = setup["grad_bpp"], \
                "Gradient memory"
        else:
            bpp, label = setup["weights_bpp"], \
                "Weights memory"
        if bpp is None:
            return []
        kind = "wrong_component_memory"
        workings = (f"parameters * {_fmt(bpp)} bytes = "
                    f"{_fmt(n)} * {_fmt(bpp)}")
        traps = [
            (2 * n if bpp != 2 else 4 * n,
             "the other precision's size -- this "
             "component is held at the stated precision"),
            (n * bpp / 8,
             "the bit count read as bytes -- divide "
             "bits by 8"),
        ]
        if setup["total_bpp"] is not None:
            traps.append((
                n * setup["total_bpp"],
                "the whole static training memory, not "
                "this component alone"))
    return _size_verdict(
        kind, label, claimed_raw, unit, claim, approx,
        n * bpp, workings, traps)


def _check_max(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    groups = match.groups()
    if groups[0] is not None:
        budget = _num(groups[0]) * _UNITS[groups[1].lower()]
        claimed_raw = groups[2]
        scale = _SCALES.get(
            (groups[3] or groups[4] or "").lower(), 1.0)
    else:
        claimed_raw = groups[5]
        scale = _SCALES.get(
            (groups[6] or groups[7] or "").lower(), 1.0)
        budget_match = _BUDGET_RE.search(sentence)
        if not budget_match:
            return []
        pair = [g for g in budget_match.groups()
                if g is not None]
        budget = _num(pair[0]) * _UNITS[pair[1].lower()]
    if budget <= 0 or _num(claimed_raw) <= 0:
        return [_issue(
            "invalid_configuration", claim,
            "Memory budget and parameter count must be "
            "positive: no such training run exists")]
    bpp, workings = _total_bpp(values)
    if bpp is None:
        return []
    setup = values["setup"]
    expected = math.floor(budget / bpp)
    traps = []
    if setup["weights_bpp"] is not None:
        traps.append((
            math.floor(budget / setup["weights_bpp"]),
            "the weights-only sizing -- gradients, "
            "master weights and optimizer states must "
            "fit in the same budget"))
    if setup["state_bpp"]:
        traps.append((
            math.floor(budget / (bpp - setup["state_bpp"])),
            "the sizing with the optimizer states "
            "forgotten -- they share the budget"))
    if setup["mixed"]:
        traps.append((
            math.floor(budget / (bpp - 4)),
            "the sizing with the fp32 master weights "
            "forgotten"
            + (" (equivalently Adam's m and v counted "
               "in fp16)" if setup["optimizer"] == "Adam"
               else "")))
    traps.append((
        math.floor(budget * 8 / bpp),
        "the budget counted in bits against a byte "
        "cost -- convert one side, not neither"))
    return _plain_verdict(
        "wrong_max_parameters",
        "Maximum trainable parameters", claimed_raw,
        scale, claim, approx, float(expected),
        f"floor(budget / bytes per parameter) = "
        f"floor({_fmt(budget)} / {_fmt(bpp)}); "
        f"{workings}; activations shrink this further",
        traps, mode="upper")


_CHECKS = (
    (_MAX_RE, _check_max),
    (_COMPONENT_RE, _check_component),
    (_BPP_RE, _check_bpp),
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
            # A total claim's wording contains component
            # and bytes-per-parameter claims; count each
            # stated value once.
            if any(match.start() < end
                   and start < match.end()
                   for start, end in claimed_spans):
                continue
            claimed_spans.append(match.span())
            results.extend(check(
                sentence, match, claim, approx))
    return results


def extract_training_memory(content: str) -> list[dict]:
    """Stated training-memory claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step training-memory issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_training_memory(step.content)
        results.append({
            "step": step,
            "training_memory_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def training_memory(traces, *,
                    agent_name: str | None = None,
                    tag: str | None = None,
                    limit: int = 10) -> dict:
    """Audit output steps for wrong training-memory maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in TRAINING_MEMORY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "training_memory_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "training_memory_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["training_memory_claims_checked"] \
                    += checked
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
                "training_memory_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong training
                # memory is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["training_memory_claims_checked"]
        by_agent.append({
            **agent, "training_memory_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["training_memory_error_rate"] is None,
        -(a["training_memory_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_training_memory_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_training_memory_claims":
            steps_with_claims,
        "training_memory_claims_checked": claims_checked,
        "training_memory_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "training_memory_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated training-memory claims in output "
            "steps are recomputed from the parameter "
            "count and setup stated with them: mixed-"
            "precision Adam holds 16 bytes per parameter "
            "(fp16 weights 2 + fp16 gradients 2 + fp32 "
            "master weights 4 + Adam m 4 + Adam v 4), so "
            "training a 7 billion parameter model needs "
            "at least 112,000,000,000 bytes (112 GB), "
            "not 14 GB (the fp16 weights alone). 8-bit "
            "Adam is 10 bytes per parameter, SGD with "
            "momentum 12 and plain SGD 8; optimizer "
            "states alone are 8 bytes per parameter for "
            "Adam. The recomputed total is static memory "
            "and a lower bound -- activations and "
            "overhead only add to it -- so totals are "
            "flagged when understated (or exact when "
            "labelled static), and a max-parameters "
            "claim only when overstated: an 80 GB budget "
            "trains at most 5 billion parameters with "
            "Adam, not 10 billion. GB is 1000**3 bytes. "
            "The judge checks that numbers appear in "
            "evidence, never sizes training, so wrong "
            "training-memory maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly "
            "that case. Correct claims are counted, so "
            "the rate is null -- not zero -- when none "
            "was stated."),
    }
