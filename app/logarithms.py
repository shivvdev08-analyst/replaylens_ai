"""Logarithms audit: grounded numbers, wrong log maths.

The judge checks whether an answer's numbers appear in the
evidence. It never takes a logarithm. So "log base 2 of 8 is
4" passes judging whenever 2, 8 and 4 are grounded somewhere
-- even though log2(8) is 3 (2^3 = 8; 4 would mean 2^4 = 16)
-- and "log10(1000) is 2" passes the same way. The powers
audit recomputes stated powers and roots but deliberately
does not parse logarithm language; this audit closes that
gap.

This audit extracts stated logarithm claims from output
steps and recomputes them:

- ``wrong_logarithm`` -- "log base 2 of 8 is 4", "log2(8) =
  4", "log_2(8) = 4", "log10(1000) is 2", "ln(e) is 2",
  including the classic traps: log of 1 is 0 in every base
  ("log base 2 of 1 is 1" is wrong), log of the base itself
  is 1, and a fraction below 1 gives a negative log ("log
  base 2 of 1/2 is -1").
- ``impossible_logarithm`` -- log of zero or a negative
  number, or a base that is zero, negative or exactly 1,
  claimed as a real value. No real exponent fixes those:
  2^x is never 0 or negative, and 1^x is always 1.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable
logarithm claim has none checked, not a perfect score
(``logarithm_error_rate`` is null then). Rounding to the
decimals shown is honoured ("log10(2) is 0.301") and an
explicitly approximate claim ("about 0.3") gets a 5%
tolerance.

Honest scope: only explicit forms stating base, argument
and claimed value in one sentence are recomputed -- a bare
"the answer is 3" is not counted. Bare "log(x)" with no
base is deliberately not parsed: school maths reads it as
base 10 and programming reads it as natural log, so
flagging either reading could punish a correct answer.
Spelled-out numbers, antilog claims and arguments that are
expressions ("ln(e^2)") are not parsed; a simple fraction
argument ("1/2") is.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
LOGARITHM_KINDS = ("wrong_logarithm", "impossible_logarithm")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_ARG = rf"(?:{_NUM}(?:\s*/\s*\d[\d,]*(?:\.\d+)?)?|e)"
_APPROX = r"(?:about|around|roughly|approximately)?\s*"
_EQ = r"(?:=|is|equals?|gives?)\s*"

# "log base 2 of 8 is 4", "logarithm base 10 of 1000 = 3"
_LOG_BASE_OF_RE = re.compile(
    rf"\blog(?:arithm)?\s+base\s+(?P<base>{_NUM}|e)\s+of\s+"
    rf"\(?\s*(?P<arg>{_ARG})\s*\)?\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_NUM})", re.IGNORECASE)
# "the logarithm of 8 to base 2 is 3", "... with base 2 ..."
_LOG_OF_BASE_RE = re.compile(
    rf"\blog(?:arithm)?\s+of\s+\(?\s*(?P<arg>{_ARG})\s*\)?\s+"
    rf"(?:to|with)\s+(?:the\s+)?base\s+(?P<base>{_NUM}|e)\s*"
    rf"{_EQ}{_APPROX}(?P<claimed>{_NUM})", re.IGNORECASE)
# "log_2(8) = 3", "log2(8) = 3", "log10(1000) is 3"
_LOG_ATTACHED_RE = re.compile(
    rf"\blog_?(?P<base>\d[\d,]*(?:\.\d+)?)\s*"
    rf"\(\s*(?P<arg>{_ARG})\s*\)\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_NUM})", re.IGNORECASE)
# "ln(e) is 1", "ln(1) = 0"
_LN_RE = re.compile(
    rf"\bln\s*\(\s*(?P<arg>{_ARG})\s*\)\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_NUM})", re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _value(raw: str) -> float:
    raw = raw.replace(",", "").strip()
    if raw.lower() == "e":
        return math.e
    if "/" in raw:
        top, bottom = raw.split("/", 1)
        return float(top) / float(bottom)
    return float(raw)


def _verdict(claim: str, claimed: float, raw: str,
             expected: float, label: str) -> dict:
    decimals = len(raw.lstrip("-").split(".")[1]) if "." in raw else 0
    tolerance = 0.5 * (10 ** -decimals)
    if re.search(r"\b(about|around|roughly|approximately)\b",
                 claim, re.IGNORECASE):
        tolerance = max(tolerance, abs(expected) * 0.05)
    tolerance = max(tolerance, abs(expected) * 1e-9)
    if abs(claimed - expected) <= tolerance + 1e-12:
        return {"kind": None, "claim": claim}
    return {"kind": "wrong_logarithm", "claim": claim,
            "detail": (f"{label} is {_fmt(expected)}, "
                       f"not {_fmt(claimed)}")}


def _impossible(claim: str, detail: str) -> dict:
    return {"kind": "impossible_logarithm", "claim": claim,
            "detail": detail}


def _log_claim(claim: str, base: float, arg: float,
               raw: str, base_label: str,
               arg_label: str) -> dict | None:
    claimed = _value(raw)
    label = f"log base {base_label} of {arg_label}"
    if arg <= 0:
        return _impossible(
            claim, f"{label} has no real value: a positive base "
                   f"to any power is never zero or negative")
    if base == 1:
        return _impossible(
            claim, "log base 1 is undefined: 1 to any power "
                   "is always 1")
    if base <= 0:
        return _impossible(
            claim, f"log base {base_label} is undefined: the "
                   f"base must be positive and not 1")
    expected = math.log(arg, base)
    # Snap near-integers: log(8, 2) is 2.9999999999999996-ish
    # territory on some platforms; the claim is about 3.
    if abs(expected - round(expected)) < 1e-9:
        expected = float(round(expected))
    if not math.isfinite(expected):
        return None
    return _verdict(claim, claimed, raw, expected, label)


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    found: list[tuple[int, int, dict]] = []

    def add(match, result):
        if result is not None:
            found.append((match.start(), match.end(), result))

    for regex in (_LOG_BASE_OF_RE, _LOG_OF_BASE_RE,
                  _LOG_ATTACHED_RE):
        for match in regex.finditer(sentence):
            base_raw = match.group("base")
            arg_raw = match.group("arg")
            try:
                base, arg = _value(base_raw), _value(arg_raw)
            except (ValueError, ZeroDivisionError):
                continue
            add(match, _log_claim(
                claim, base, arg, match.group("claimed"),
                base_raw, arg_raw.replace(" ", "")))
    for match in _LN_RE.finditer(sentence):
        arg_raw = match.group("arg")
        try:
            arg = _value(arg_raw)
        except (ValueError, ZeroDivisionError):
            continue
        add(match, _log_claim(
            claim, math.e, arg, match.group("claimed"),
            "e", arg_raw.replace(" ", "")))

    found.sort(key=lambda item: item[0])
    results, covered_until = [], -1
    for start, end, result in found:
        if start < covered_until:
            continue  # overlapping form already counted
        covered_until = end
        results.append(result)
    return results


def extract_logarithms(content: str) -> list[dict]:
    """Stated logarithm claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.!?])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step logarithm issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_logarithms(step.content)
        results.append({
            "step": step,
            "logarithm_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def logarithms(traces, *, agent_name: str | None = None,
               tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated logarithm claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in LOGARITHM_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "logarithm_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["logarithm_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["logarithm_claims_checked"]
                agent["logarithm_claims_checked"] += result[
                    "logarithm_claims_checked"]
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
                "logarithm_claims_checked": result[
                    "logarithm_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong logs is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["logarithm_claims_checked"]
        by_agent.append({**agent, "logarithm_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["logarithm_error_rate"] is None,
        -(a["logarithm_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_logarithm_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_logarithm_claims": steps_with_claims,
        "logarithm_claims_checked": claims_checked,
        "logarithm_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "logarithm_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated logarithm claims in output steps are "
            "recomputed: log base 2 of 8 is 3, not 4 (2^3 = 8; "
            "4 would mean 2^4 = 16), log10(1000) is 3, ln(e) "
            "is 1, and log of 1 is 0 in every base. The judge "
            "checks that numbers appear in evidence, never "
            "takes a logarithm, so wrong log maths passes "
            "judging whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Only explicit forms stating base, argument "
            "and claimed value are checked; a bare \"the answer "
            "is 3\" is not counted, and bare log(x) with no "
            "base is skipped because school maths reads it as "
            "base 10 and programming as natural log. Log of "
            "zero or a negative number, and base 1, 0 or "
            "negative, are impossible. Correct claims are "
            "counted, so the rate is null -- not zero -- when "
            "none was stated. Spelled-out numbers and antilog "
            "claims are not parsed."),
    }
