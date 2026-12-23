"""Inference-latency audit: grounded, wrong latency maths.

The judge checks whether an answer's numbers appear in the
evidence. It never adds up a generation. So "TTFT 200 ms,
TPOT 20 ms, 101 output tokens, total latency 2.0 seconds"
passes judging whenever 2 seconds is grounded -- even
though 2.0 seconds is the decode phase alone. The first
token arrives after TTFT and each of the remaining
``n - 1`` tokens takes one TPOT, so the total is
``200 + 100 * 20 = 2,200 ms`` (2.2 seconds). The same gap
covers counting the first token twice (TTFT + n * TPOT),
quoting the decode rate as the overall throughput, reading
a TPOT in milliseconds as tokens per second, and sizing
how many tokens fit a latency budget without the ``+1``
for the first token.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence (only sentences in an inference-latency context
-- TTFT, TPOT, inter-token latency, decode/overall
throughput, tokens per second, latency budget -- so
unrelated timings are not flagged here):

- ``wrong_total_latency`` -- TTFT + (output tokens - 1)
  * TPOT. Decode-only, TTFT-forgotten and
  first-token-counted-twice values are named.
- ``wrong_decode_time`` -- (output tokens - 1) * TPOT:
  decode starts after the first token, so 101 tokens at
  20 ms TPOT decode for 2,000 ms, not 2,020 ms.
- ``wrong_decode_throughput`` -- 1 / TPOT in tokens per
  second (20 ms TPOT is 50 tokens/second, not 20 -- the
  millisecond figure read as a rate -- and not 1 / TTFT).
- ``wrong_overall_throughput`` -- output tokens / total
  latency, TTFT included, so it is always below the
  decode rate for a finite answer; quoting the decode
  rate as the overall rate is named. A bare "throughput"
  claim is accepted if it matches either rate, since
  both usages exist; only a labelled decode/overall
  claim is held to its own rate.
- ``wrong_max_output_tokens`` -- floor((latency budget
  - TTFT) / TPOT) + 1. Forgetting the first token or
  forgetting TTFT is named; only an overstated maximum
  is flagged, since queueing and overhead shrink what
  fits.
- ``invalid_configuration`` -- a non-positive TTFT,
  TPOT, output-token count or latency budget, or a
  budget below TTFT (not even the first token fits).

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``inference_latency_error_rate`` is null then).

Honest scope: TTFT and TPOT are treated as the stated
constants they are presented as; in reality TPOT varies
with batch size, context length and speculative decoding,
and TTFT includes queueing and prefill, so this checks
the arithmetic of stated figures, not a serving system.
Batch/continuous-batching aggregate throughput across
requests, prompt-processing (prefill) rates and
spelled-out numbers are not parsed. "About" widens
tolerance to 5%; otherwise tolerance is half a unit of
the last decimal shown.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

INFERENCE_LATENCY_KINDS = (
    "wrong_total_latency",
    "wrong_decode_time",
    "wrong_decode_throughput",
    "wrong_overall_throughput",
    "wrong_max_output_tokens",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|equals?|of)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:ttft|tpot|time\s+to\s+first\s+token|"
    r"time\s+per\s+(?:output\s+)?token|"
    r"inter[-\s]token\s+latency|"
    r"(?:decode|overall|end[-\s]to[-\s]end|output)\s+"
    r"(?:throughput|latency|time)|"
    r"tokens?\s+(?:per\s+second|/s\b)|tok/s|"
    r"latency\s+budget|total\s+latency)\b",
    re.IGNORECASE)

_UNIT = r"(milliseconds?|ms|seconds?|secs?|s)\b"
_FACTORS = {"ms": 1.0, "millisecond": 1.0,
            "milliseconds": 1.0, "s": 1000.0,
            "sec": 1000.0, "secs": 1000.0,
            "second": 1000.0, "seconds": 1000.0}
_TIME = _APPROX + rf"({_NUM})\s*{_UNIT}"

_TTFT_RE = re.compile(
    r"\b(?:ttft|time\s+to\s+first\s+token)\b"
    r"(?:\s+(?:is|of|=|:))?\s*" + _TIME
    + r"|\bfirst\s+token\b.{0,30}?\b(?:in|after|at)\s+"
    + _TIME,
    re.IGNORECASE)
_TPOT_RE = re.compile(
    r"\b(?:tpot|time\s+per\s+(?:output\s+)?token|"
    r"inter[-\s]token\s+latency|"
    r"per[-\s]token\s+(?:latency|decode\s+time))\b"
    r"(?:\s+(?:is|of|=|:))?\s*" + _TIME
    + r"|(?<![\w.])" + _TIME
    + r"\s+per\s+(?:output\s+)?token\b",
    re.IGNORECASE)
_TOKENS_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s*(?:output\s+tokens?|"
    r"tokens?\s+(?:generated|of\s+output)|"
    r"generated\s+tokens?)\b"
    rf"|\boutput\s+of\s+({_NUM})\s+tokens?\b"
    rf"|\bgenerat(?:e|es|ing)\s+({_NUM})\s+tokens?\b",
    re.IGNORECASE)
_TOTAL_RE = re.compile(
    r"\b(?:total|end[-\s]to[-\s]end|e2e|overall)\s+"
    r"latency\b" + _CONN + _TIME
    + r"|\blatency\s+(?:in\s+total\s+)?(?:is|=|:)\s*"
    + _TIME,
    re.IGNORECASE)
_DECODE_TIME_RE = re.compile(
    r"\bdecode\s+(?:time|latency|phase)\b"
    r"(?!\s+per\s+token)" + _CONN + _TIME,
    re.IGNORECASE)
_THROUGHPUT_RE = re.compile(
    r"\b(decode|overall|end[-\s]to[-\s]end|output)?\s*"
    r"throughput\b" + _CONN + _APPROX
    + rf"({_NUM})\s*(?:tokens?\s*(?:per\s+second|/s)|"
    r"tok/s)\b",
    re.IGNORECASE)
_BUDGET_RE = re.compile(
    r"\blatency\s+budget\b" + _CONN + _TIME
    + r"|\bwithin\s+(?:a\s+)?" + _TIME,
    re.IGNORECASE)
_MAX_RE = re.compile(
    r"\b(?:maximum|max|at\s+most)\s+(?:of\s+)?"
    r"output\s+tokens?\s+(?:is\s+)?"
    + _APPROX + rf"({_NUM})\b"
    + r"|\b(?:maximum|max|at\s+most)\s+(?:of\s+)?"
    + _APPROX + rf"({_NUM})\s*(?:output\s+)?tokens?\b"
    + r"|\bcan\s+generate\s+" + _APPROX
    + rf"({_NUM})\s*(?:output\s+)?tokens?\b",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _time_ms(match):
    """(raw, factor, ms) from a match ending in _TIME."""
    groups = [g for g in match.groups() if g is not None]
    raw, unit = groups[-2], groups[-1].lower()
    factor = _FACTORS[unit]
    return raw, factor, _num(raw) * factor


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {}
    match = _TTFT_RE.search(sentence)
    if match:
        values["ttft"] = _time_ms(match)[2]
    match = _TPOT_RE.search(sentence)
    if match:
        values["tpot"] = _time_ms(match)[2]
    match = _TOKENS_RE.search(sentence)
    if match:
        raw = next(g for g in match.groups() if g is not None)
        values["tokens"] = _num(raw)
    match = _BUDGET_RE.search(sentence)
    if match:
        values["budget"] = _time_ms(match)[2]
    labels = {"ttft": "TTFT", "tpot": "TPOT",
              "tokens": "Output-token count",
              "budget": "Latency budget"}
    for field, label in labels.items():
        value = values.get(field)
        if value is not None and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"{label} of {_fmt(value)} is not "
                f"positive: no such generation exists")]
    if "budget" in values and "ttft" in values \
            and values["budget"] < values["ttft"]:
        return None, [_issue(
            "invalid_configuration", claim,
            f"Latency budget of {_fmt(values['budget'])} "
            f"ms is below the TTFT of "
            f"{_fmt(values['ttft'])} ms: not even the "
            f"first token fits")]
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


def _total_ms(values):
    return values["ttft"] + (values["tokens"] - 1) \
        * values["tpot"]


def _check_total(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not {"ttft", "tpot", "tokens"} <= values.keys():
        return []
    raw, factor, _ = _time_ms(match)
    ttft, tpot, n = (values["ttft"], values["tpot"],
                     values["tokens"])
    traps = [
        ((n - 1) * tpot,
         "the decode phase alone -- TTFT is spent "
         "before the first token, so it belongs in "
         "the total"),
        (ttft + n * tpot,
         "TTFT plus a TPOT for every token -- the "
         "first token is already counted in TTFT, so "
         "only the remaining n - 1 tokens add a TPOT"),
        (n * tpot,
         "a TPOT for every token with TTFT forgotten "
         "-- the first token costs TTFT, not one TPOT"),
        (ttft + tpot,
         "TTFT plus a single TPOT -- every token "
         "after the first adds one"),
    ]
    return _verdict(
        "wrong_total_latency", "Total latency", raw,
        factor, claim, approx, _total_ms(values), "ms",
        f"TTFT + (tokens - 1) * TPOT = {_fmt(ttft)} + "
        f"({_fmt(n)} - 1) * {_fmt(tpot)}", traps)


def _check_decode_time(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not {"tpot", "tokens"} <= values.keys():
        return []
    raw, factor, _ = _time_ms(match)
    tpot, n = values["tpot"], values["tokens"]
    traps = [
        (n * tpot,
         "a TPOT for every token -- decode produces "
         "the tokens after the first, so it runs "
         "n - 1 times"),
    ]
    if "ttft" in values:
        traps.append((
            _total_ms(values),
            "the whole end-to-end latency including "
            "TTFT, not the decode phase alone"))
    return _verdict(
        "wrong_decode_time", "Decode time", raw, factor,
        claim, approx, (n - 1) * tpot, "ms",
        f"(tokens - 1) * TPOT = ({_fmt(n)} - 1) * "
        f"{_fmt(tpot)}", traps)


def _check_throughput(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    label = (match.group(1) or "").lower()
    raw = match.group(2)
    decode = (1000.0 / values["tpot"]
              if "tpot" in values else None)
    overall = None
    if {"ttft", "tpot", "tokens"} <= values.keys():
        overall = values["tokens"] * 1000.0 \
            / _total_ms(values)
    if label == "decode":
        kind, expected = "wrong_decode_throughput", decode
        workings = (f"1000 / TPOT = 1000 / "
                    f"{_fmt(values['tpot'])}"
                    if decode is not None else "")
    elif label in ("overall", "end-to-end", "end to end"):
        kind = "wrong_overall_throughput"
        expected = overall
        workings = (
            f"tokens / total latency = "
            f"{_fmt(values['tokens'])} tokens in "
            f"{_fmt(_total_ms(values))} ms"
            if overall is not None else "")
    else:
        # Bare "throughput": either rate is a real usage,
        # so only flag a value matching neither.
        candidates = [c for c in (decode, overall)
                      if c is not None]
        if not candidates:
            return []
        claimed = _num(raw)
        for candidate in candidates:
            tolerance = _tolerance(raw, 1.0, candidate,
                                   approx)
            if abs(claimed - candidate) <= tolerance:
                return [{"kind": None, "claim": claim}]
        kind = ("wrong_overall_throughput"
                if overall is not None
                else "wrong_decode_throughput")
        expected = overall if overall is not None else decode
        workings = (
            f"decode rate 1000 / TPOT and overall rate "
            f"tokens / total latency; neither matches")
    if expected is None:
        return []
    traps = []
    if "tpot" in values:
        traps.append((
            values["tpot"],
            "the TPOT figure in milliseconds read as a "
            "rate -- tokens per second is 1000 / TPOT, "
            "its reciprocal scaled"))
    if "ttft" in values:
        traps.append((
            1000.0 / values["ttft"],
            "1 / TTFT -- TTFT prices the first token, "
            "not the decode rate"))
    if decode is not None:
        traps.append((
            decode,
            "the decode rate -- overall throughput "
            "includes TTFT, so it is lower for a "
            "finite answer"))
    if overall is not None:
        traps.append((
            overall,
            "the overall rate including TTFT -- the "
            "decode rate is 1 / TPOT alone"))
    return _verdict(
        kind,
        "Decode throughput" if kind.startswith(
            "wrong_decode") else "Overall throughput",
        raw, 1.0, claim, approx, expected,
        "tokens/second", workings, traps)


def _check_max(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not {"budget", "ttft", "tpot"} <= values.keys():
        return []
    raw = next(g for g in match.groups() if g is not None)
    budget, ttft, tpot = (values["budget"], values["ttft"],
                          values["tpot"])
    expected = math.floor((budget - ttft) / tpot) + 1
    traps = [
        (math.floor(budget / tpot) + 1,
         "the sizing with TTFT forgotten -- the first "
         "token spends TTFT out of the same budget"),
        (math.floor(budget / tpot),
         "the budget divided by TPOT -- TTFT is "
         "forgotten and the first token is not added "
         "back"),
        (math.floor((budget - ttft) / tpot),
         "the decode steps that fit, without the "
         "first token -- that token arrives at TTFT, "
         "so the count is steps + 1"),
    ]
    return _verdict(
        "wrong_max_output_tokens",
        "Maximum output tokens", raw, 1.0, claim, approx,
        float(expected), "tokens",
        f"floor((budget - TTFT) / TPOT) + 1 = "
        f"floor(({_fmt(budget)} - {_fmt(ttft)}) / "
        f"{_fmt(tpot)}) + 1; queueing and overhead "
        f"shrink this further", traps, mode="upper")


_CHECKS = (
    (_MAX_RE, _check_max),
    (_THROUGHPUT_RE, _check_throughput),
    (_DECODE_TIME_RE, _check_decode_time),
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


def extract_inference_latency(content: str) -> list[dict]:
    """Stated inference-latency claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step inference-latency issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_inference_latency(step.content)
        results.append({
            "step": step,
            "inference_latency_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def inference_latency(traces, *,
                      agent_name: str | None = None,
                      tag: str | None = None,
                      limit: int = 10) -> dict:
    """Audit output steps for wrong inference-latency maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in INFERENCE_LATENCY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "inference_latency_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "inference_latency_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["inference_latency_claims_checked"] \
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
                "inference_latency_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong latency
                # maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["inference_latency_claims_checked"]
        by_agent.append({
            **agent, "inference_latency_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["inference_latency_error_rate"] is None,
        -(a["inference_latency_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_inference_latency_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_inference_latency_claims":
            steps_with_claims,
        "inference_latency_claims_checked": claims_checked,
        "inference_latency_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "inference_latency_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated inference-latency claims in output "
            "steps are recomputed from the TTFT, TPOT and "
            "output-token count stated with them: total "
            "latency is TTFT + (tokens - 1) * TPOT, so "
            "TTFT 200 ms and TPOT 20 ms for 101 output "
            "tokens is 2,200 ms, not 2,000 ms (the decode "
            "phase alone) and not 2,220 ms (first token "
            "counted twice). Decode throughput is "
            "1 / TPOT (50 tokens/second at 20 ms TPOT, "
            "not 20), overall throughput divides the "
            "token count by the total latency including "
            "TTFT, and a latency budget fits "
            "floor((budget - TTFT) / TPOT) + 1 tokens. "
            "A bare throughput claim matching either "
            "rate is accepted. The judge checks that "
            "numbers appear in evidence, never adds up a "
            "generation, so wrong latency maths passes "
            "judging whenever its numbers are grounded "
            "-- judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero -- "
            "when none was stated."),
    }
