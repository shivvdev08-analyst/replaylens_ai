"""Unit-conversion audit: grounded numbers, wrong conversion.

The judge checks whether an answer's numbers appear in the evidence.
It never converts units. So "the trail is 10 km, which is 5 miles"
passes judging whenever both 10 and 5 appear somewhere in the
evidence -- even though 10 km is 6.21 miles. The same shape covers
"100 °C is 200 °F" (it is 212 °F), "60 mph = 100 km/h" (96.6), and
"1 kg = 2.0 lb" (2.20 lb).

This audit extracts stated conversions from output steps -- "X unit
= Y unit", "X unit is/equals Y unit", "X unit (Y unit)", "X unit, or
Y unit" -- and recomputes them from exact conversion factors:

- ``wrong_conversion`` -- same dimension, but the claimed value is
  outside rounding tolerance for the decimals shown.
- ``incompatible_units`` -- the two units measure different things
  ("5 kg is 10 km"), so no conversion between them exists.

Correct conversions are counted too, so the error rate has a
denominator: an agent that never converts has no conversions
checked, not a perfect score (``conversion_error_rate`` is null
then). Tolerance honours the precision shown -- half a unit in the
last claimed decimal, or 1% of the expected value, whichever is
larger, so "10 km = 6 miles" (rounded) is clean while "= 5 miles"
is not. An explicit approximation marker (about, roughly, ~, ≈)
widens tolerance to 5%.

Honest scope: length, mass, volume, time, speed and temperature
(°C/°F/K, affine) only. Data sizes (KB/MB) are not parsed because
1000- vs 1024-based conventions make them ambiguous; gallons/cups
use US definitions; ranges ("10-12 km") and spelled-out numbers
("ten kilometres") are not parsed. A conversion the agent states
without an explicit connector is not extracted.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
CONVERSION_KINDS = ("wrong_conversion", "incompatible_units")

# alias -> (dimension, factor to the dimension's base unit)
_UNITS: dict[str, tuple[str, float]] = {}
def _add(dimension, factor, *aliases):
    for alias in aliases:
        _UNITS[alias] = (dimension, factor)

_add("length", 0.001, "mm", "millimetre", "millimetres",
     "millimeter", "millimeters")
_add("length", 0.01, "cm", "centimetre", "centimetres",
     "centimeter", "centimeters")
_add("length", 1.0, "m", "metre", "metres", "meter", "meters")
_add("length", 1000.0, "km", "kilometre", "kilometres",
     "kilometer", "kilometers")
_add("length", 0.0254, "in", "inch", "inches")
_add("length", 0.3048, "ft", "foot", "feet")
_add("length", 0.9144, "yd", "yard", "yards")
_add("length", 1609.344, "mi", "mile", "miles")
_add("mass", 1e-6, "mg", "milligram", "milligrams")
_add("mass", 0.001, "g", "gram", "grams", "gramme", "grammes")
_add("mass", 1.0, "kg", "kilogram", "kilograms")
_add("mass", 1000.0, "tonne", "tonnes")
_add("mass", 0.028349523125, "oz", "ounce", "ounces")
_add("mass", 0.45359237, "lb", "lbs", "pound", "pounds")
_add("volume", 0.001, "ml", "millilitre", "millilitres",
     "milliliter", "milliliters")
_add("volume", 1.0, "l", "litre", "litres", "liter", "liters")
_add("volume", 3.785411784, "gallon", "gallons")
_add("volume", 0.2365882365, "cup", "cups")
_add("time", 0.001, "ms", "millisecond", "milliseconds")
_add("time", 1.0, "s", "sec", "secs", "second", "seconds")
_add("time", 60.0, "min", "mins", "minute", "minutes")
_add("time", 3600.0, "h", "hr", "hrs", "hour", "hours")
_add("time", 86400.0, "day", "days")
_add("time", 604800.0, "week", "weeks")
_add("speed", 1.0, "m/s")
_add("speed", 1000 / 3600, "km/h", "kmh", "kmph")
_add("speed", 0.44704, "mph")
# Temperature is affine, handled separately; factor unused.
_add("temperature", 1.0, "°c", "celsius", "°f", "fahrenheit",
     "°k", "kelvin")

_TEMP = {"°c": "c", "celsius": "c", "°f": "f", "fahrenheit": "f",
         "°k": "k", "kelvin": "k"}

_UNIT_ALT = "|".join(
    re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|approximately|approx\.?|roughly|around|nearly|almost|~|≈)"
_CONNECTOR = (
    r"(?:=|≈|~|is\s+equal\s+to|equals?|is\s+equivalent\s+to|"
    r"equivalent\s+to|converts?\s+to|,?\s+which\s+is|"
    r",?\s+that\s+is|is|,?\s+or|,?\s+i\.e\.?,?)")
_CONVERSION_RE = re.compile(
    rf"(?P<approx1>{_APPROX}\s+)?"
    rf"(?P<v1>{_NUM})\s*(?P<u1>{_UNIT_ALT})(?![a-z/])"
    rf"\s*(?:{_CONNECTOR}\s*|\(\s*)"
    rf"(?P<approx2>{_APPROX}\s+)?"
    rf"(?P<v2>{_NUM})\s*(?P<u2>{_UNIT_ALT})(?![a-z/])",
    re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _to_celsius(value: float, scale: str) -> float:
    if scale == "c":
        return value
    if scale == "f":
        return (value - 32) * 5 / 9
    return value - 273.15


def _from_celsius(value: float, scale: str) -> float:
    if scale == "c":
        return value
    if scale == "f":
        return value * 9 / 5 + 32
    return value + 273.15


def _expected(v1: float, u1: str, u2: str) -> float | None:
    """v1 in u1 expressed in u2, or None if dimensions differ."""
    dim1, factor1 = _UNITS[u1]
    dim2, factor2 = _UNITS[u2]
    if dim1 != dim2:
        return None
    if dim1 == "temperature":
        return _from_celsius(_to_celsius(v1, _TEMP[u1]), _TEMP[u2])
    return v1 * factor1 / factor2


def extract_conversions(content: str) -> list[dict]:
    """Stated conversions in one output, each checked."""
    results = []
    for match in _CONVERSION_RE.finditer(content):
        # Compound measures ("5 ft 10 in is 178 cm", "1 h 30 min is
        # 90 minutes") state one quantity in two units; the tail
        # alone is not a conversion claim.
        if re.search(rf"{_NUM}\s*(?:{_UNIT_ALT})\s*$",
                     content[:match.start()], re.IGNORECASE):
            continue
        v1 = float(match.group("v1").replace(",", ""))
        v2_text = match.group("v2").replace(",", "")
        v2 = float(v2_text)
        u1 = match.group("u1").lower()
        u2 = match.group("u2").lower()
        approximate = bool(match.group("approx1")
                           or match.group("approx2")
                           or "≈" in match.group(0)
                           or "~" in match.group(0))
        claim = _preview(match.group(0))
        expected = _expected(v1, u1, u2)
        if expected is None:
            results.append({
                "kind": "incompatible_units", "claim": claim,
                "claimed": v2, "expected": None,
                "detail": (f"{u1} measures {_UNITS[u1][0]} and {u2} "
                           f"measures {_UNITS[u2][0]}; no conversion "
                           "between them exists")})
            continue
        decimals = (len(v2_text.split(".")[1])
                    if "." in v2_text else 0)
        tolerance = max(0.5 * 10 ** -decimals, 0.01 * abs(expected))
        if approximate:
            tolerance = max(tolerance, 0.05 * abs(expected))
        if abs(v2 - expected) <= tolerance:
            results.append({"kind": None, "claim": claim,
                            "claimed": v2,
                            "expected": round(expected, 4)})
        else:
            results.append({
                "kind": "wrong_conversion", "claim": claim,
                "claimed": v2, "expected": round(expected, 4),
                "detail": (f"{v1:g} {u1} is {expected:.4g} {u2}, "
                           f"not {v2:g} {u2}")})
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step conversion issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        conversions = extract_conversions(step.content)
        results.append({
            "step": step,
            "conversions_checked": len(conversions),
            "issues": [c for c in conversions if c["kind"]]})
    return results


def unit_conversions(traces, *, agent_name: str | None = None,
                     tag: str | None = None,
                     limit: int = 10) -> dict:
    """Audit output steps for wrong stated unit conversions."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_conversions = 0
    conversions_checked = 0
    by_kind = {kind: 0 for kind in CONVERSION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "conversions_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["conversions_checked"]:
                steps_with_conversions += 1
                conversions_checked += result["conversions_checked"]
                agent["conversions_checked"] += (
                    result["conversions_checked"])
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
                "conversions_checked": result["conversions_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with a wrong conversion is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["conversions_checked"]
        by_agent.append({**agent, "conversion_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["conversion_error_rate"] is None,
                                 -(a["conversion_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif conversions_checked == 0:
        verdict = "no_conversions"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_conversions": steps_with_conversions,
        "conversions_checked": conversions_checked,
        "conversions_correct": conversions_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "conversion_error_rate": (
            round(total_errors / conversions_checked, 3)
            if conversions_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated conversions in output steps (\"10 km is 5 "
            "miles\", \"100 °C = 200 °F\", parenthetical and \"or\" "
            "forms) are recomputed from exact factors for length, "
            "mass, volume, time, speed and temperature. The judge "
            "checks that numbers appear in evidence, never that a "
            "conversion between them is right, so a wrong conversion "
            "passes judging whenever both numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that case. "
            "Tolerance honours the decimals shown (half a unit in "
            "the last place, or 1%); about/roughly/≈ widens it to "
            "5%. Correct conversions are counted, so the rate is "
            "null -- not zero -- when none was stated. Data sizes "
            "(KB/MB) are not parsed (1000 vs 1024 ambiguity); "
            "gallons/cups are US definitions; ranges and "
            "spelled-out numbers are not parsed."),
    }
