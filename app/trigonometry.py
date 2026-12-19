"""Trigonometry audit: grounded numbers, wrong trig maths.

The judge checks whether an answer's numbers appear in the
evidence. It never takes a sine. So "sin 30 degrees is 0.6"
passes judging whenever 30 and 0.6 are grounded somewhere --
even though sin 30 degrees is 0.5 -- and "tan 90 degrees is
0" passes the same way, even though tan 90 degrees is
undefined. The geometry audit recomputes areas but does not
parse trig functions; this audit closes that gap.

This audit extracts stated trig claims from output steps and
recomputes them:

- ``wrong_trig_value`` -- "sin 30 degrees is 0.6",
  "cos(60°) = 0.6", "tan 45 degrees is 2", "sin(pi/6) is
  0.6", including the classic traps sin 0 = 0, cos 0 = 1,
  sin 90 = 1, cos 90 = 0, tan 45 = 1, and reciprocal
  functions sec/csc/cot. Claiming a defined value is
  "undefined" is also this kind.
- ``undefined_trig_value`` -- a finite value claimed where
  the function is undefined: tan/sec at 90 degrees (plus
  multiples of 180), cot/csc at 0/180 degrees. Correctly
  stating "undefined" there is counted correct.

Angles must carry a unit -- degrees/°/deg, radians/rad, or a
pi fraction such as pi/6 (radians by convention). A bare
"sin(30) is 0.5" is not parsed: 30 degrees and 30 radians
give different values, so guessing the unit would misread
correct answers (the same reason bare log(x) is skipped).
Claimed values may be decimals, simple fractions ("1/2")
or sqrt forms ("sqrt(3)/2"). Rounding is honoured to the
decimal places stated ("sin 45 degrees is 0.71" is correct
rounding of 0.7071...); an explicitly approximate claim
("about 0.7") gets a 5% tolerance (minimum 0.01, since
sine/cosine values sit near zero). Correct claims are
counted too, so the error rate has a denominator: an agent
that never states a checkable trig claim has none checked,
not a perfect score (``trigonometry_error_rate`` is null
then).

Honest scope: only explicit forms stating the function,
angle with unit, and claimed value in one sentence are
recomputed -- a bare "the answer is 0.5" is not counted.
Inverse trig (arcsin), hyperbolic functions, identities
(sin^2 + cos^2 = 1) and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
TRIGONOMETRY_KINDS = ("wrong_trig_value", "undefined_trig_value")

_FUNCTIONS = {
    "sin": "sin", "sine": "sin",
    "cos": "cos", "cosine": "cos",
    "tan": "tan", "tangent": "tan",
    "sec": "sec", "secant": "sec",
    "csc": "csc", "cosecant": "csc",
    "cot": "cot", "cotangent": "cot",
}
_NUM = r"-?\d[\d,]*(?:\.\d+)?"
# Angle with an explicit unit, or a pi fraction (radians).
_ANGLE = (
    rf"(?:(?P<pi>-?\s*(?:pi|π)(?:\s*/\s*\d+(?:\.\d+)?)?)"
    rf"(?:\s*(?:radians?|rad))?"
    rf"|(?P<deg>{_NUM})\s*(?:degrees?|°|deg\b)"
    rf"|(?P<rad>{_NUM})\s*(?:radians?|rad\b))")
_CLAIMED = (
    r"(?:undefined|not\s+defined|infinity|infinite"
    r"|-?\s*(?:sqrt\s*\(\s*\d+(?:\.\d+)?\s*\)|√\s*\d+(?:\.\d+)?)"
    r"(?:\s*/\s*\d+(?:\.\d+)?)?"
    r"|-?\d+(?:\.\d+)?\s*/\s*(?:sqrt\s*\(\s*\d+(?:\.\d+)?\s*\)"
    r"|√\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"|-?\d[\d,]*(?:\.\d+)?)")
_TRIG_RE = re.compile(
    rf"\b(?P<func>{'|'.join(_FUNCTIONS)})\b\s*(?:of\s+)?\(?\s*"
    rf"{_ANGLE}\s*\)?\s*(?:=|is|equals?|gives?)\s*"
    rf"(?P<approx>about|around|roughly|approximately)?\s*"
    rf"(?P<claimed>{_CLAIMED})",
    re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e18:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _angle_radians(match) -> tuple[float, str]:
    if match.group("pi"):
        raw = match.group("pi").replace(" ", "")
        sign = -1.0 if raw.startswith("-") else 1.0
        body = raw.lstrip("-")
        parts = body.split("/")
        denom = float(parts[1]) if len(parts) > 1 else 1.0
        label = "pi" + (f"/{_fmt(denom)}" if denom != 1 else "")
        return sign * math.pi / denom, (
            ("-" if sign < 0 else "") + label)
    if match.group("deg") is not None:
        degrees = float(match.group("deg").replace(",", ""))
        return math.radians(degrees), f"{_fmt(degrees)} degrees"
    radians = float(match.group("rad").replace(",", ""))
    return radians, f"{_fmt(radians)} radians"


def _claimed_value(raw: str) -> float | None:
    """Claimed number, or None for undefined/infinity claims."""
    text = raw.strip().lower().replace(",", "").replace(" ", "")
    if text in ("undefined", "notdefined", "infinity", "infinite"):
        return None
    if "/" in text:
        num, den = text.split("/", 1)
        return _claimed_value(num) / _claimed_value(den)
    if text.startswith("sqrt("):
        return math.sqrt(float(text[5:-1]))
    if text.startswith("√"):
        return math.sqrt(float(text[1:]))
    if text.startswith("-sqrt("):
        return -math.sqrt(float(text[6:-1]))
    if text.startswith("-√"):
        return -math.sqrt(float(text[2:]))
    return float(text)


def _expected(func: str, radians: float) -> float | None:
    """Trig value, or None where the function is undefined."""
    sine, cosine = math.sin(radians), math.cos(radians)
    # Snap exact-angle float noise (cos 90 deg = 6e-17) to 0
    # so undefined detection and details read cleanly.
    if abs(sine) < 1e-12:
        sine = 0.0
    if abs(cosine) < 1e-12:
        cosine = 0.0
    if func == "sin":
        return sine
    if func == "cos":
        return cosine
    if func == "tan":
        return None if cosine == 0 else sine / cosine
    if func == "sec":
        return None if cosine == 0 else 1 / cosine
    if func == "csc":
        return None if sine == 0 else 1 / sine
    return None if sine == 0 else cosine / sine  # cot


def _tolerance(raw: str, expected: float, approx: bool) -> float:
    if approx:
        return max(abs(expected) * 0.05, 0.01)
    text = raw.strip()
    if "/" in text or "sqrt" in text.lower() or "√" in text:
        return 1e-9  # exact forms get no rounding slack
    if "." in text:
        places = len(text.split(".", 1)[1].strip())
        return 0.5 * 10 ** -places + 1e-12
    return 1e-9


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    results = []
    for match in _TRIG_RE.finditer(sentence):
        func = _FUNCTIONS[match.group("func").lower()]
        radians, angle_label = _angle_radians(match)
        label = f"{func} {angle_label}"
        expected = _expected(func, radians)
        raw = match.group("claimed")
        claimed = _claimed_value(raw)
        if expected is None:
            if claimed is None:
                results.append({"kind": None, "claim": claim})
            else:
                results.append({
                    "kind": "undefined_trig_value", "claim": claim,
                    "detail": (f"{label} is undefined, "
                               f"not {_fmt(claimed)}")})
            continue
        if claimed is None:
            results.append({
                "kind": "wrong_trig_value", "claim": claim,
                "detail": (f"{label} is {_fmt(expected)}, "
                           f"not undefined")})
            continue
        tolerance = _tolerance(
            raw, expected, bool(match.group("approx")))
        if abs(claimed - expected) <= tolerance:
            results.append({"kind": None, "claim": claim})
        else:
            results.append({
                "kind": "wrong_trig_value", "claim": claim,
                "detail": (f"{label} is {_fmt(expected)}, "
                           f"not {_fmt(claimed)}")})
    return results


def extract_trigonometry(content: str) -> list[dict]:
    """Stated trig claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step trigonometry issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_trigonometry(step.content)
        results.append({
            "step": step,
            "trigonometry_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def trigonometry(traces, *, agent_name: str | None = None,
                 tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated trig claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in TRIGONOMETRY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "trigonometry_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["trigonometry_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "trigonometry_claims_checked"]
                agent["trigonometry_claims_checked"] += result[
                    "trigonometry_claims_checked"]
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
                "trigonometry_claims_checked": result[
                    "trigonometry_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong trig is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["trigonometry_claims_checked"]
        by_agent.append({**agent, "trigonometry_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["trigonometry_error_rate"] is None,
        -(a["trigonometry_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_trigonometry_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_trigonometry_claims": steps_with_claims,
        "trigonometry_claims_checked": claims_checked,
        "trigonometry_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "trigonometry_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated trig claims in output steps are recomputed: "
            "sin 30 degrees is 0.5, not 0.6, cos 90 degrees "
            "is 0, tan 45 degrees is 1, and tan 90 degrees "
            "is undefined. The judge checks that numbers "
            "appear in evidence, never takes a sine, so wrong "
            "trig maths passes judging whenever its numbers "
            "are grounded -- judge_passed=true on a worst "
            "step is exactly that case. Angles must carry a "
            "unit (degrees, radians or a pi fraction); a bare "
            "sin(30) is ambiguous and not counted, and a bare "
            "\"the answer is 0.5\" is not counted either. "
            "Rounding to the stated decimal places is "
            "honoured. Correct claims are counted, so the "
            "rate is null -- not zero -- when none was "
            "stated. Inverse trig, identities and spelled-out "
            "numbers are not parsed."),
    }
