"""Geometry audit: grounded numbers, wrong area/perimeter maths.

The judge checks whether an answer's numbers appear in the evidence.
It never applies a geometry formula. So "a rectangle 5 metres by
4 metres has an area of 25 square metres" passes judging whenever
5, 4 and 25 are grounded somewhere -- even though 5 x 4 is 20. No
stated expression appears for the arithmetic audit either: the
formula is implied by the words "rectangle" and "area", which is
exactly the figure a reader then builds or buys flooring from.

This audit extracts stated geometry claims from output steps and
recomputes them:

- ``wrong_area`` -- rectangle (length x width), square (side^2),
  triangle (base x height / 2), circle (pi x radius^2, or
  pi x (diameter/2)^2).
- ``wrong_perimeter`` -- rectangle (2 x (length + width)), square
  (4 x side), triangle (sum of the three sides).
- ``wrong_circumference`` -- circle (2 x pi x radius, or
  pi x diameter).
- ``impossible_geometry`` -- a negative claimed area/perimeter, or
  triangle sides that violate the triangle inequality (the longest
  side is at least the sum of the other two, so no such triangle
  exists whatever perimeter is claimed).

Length units (mm/cm/m/km, inches/feet/yards) are converted exactly,
so "a rectangle 2 metres by 50 centimetres has an area of 100
square metres" is checked as 1, and a claimed unit converts the
expected figure into it (squared for area). A claim with no unit is
read in the first dimension's unit.

Correct claims are counted too, so the error rate has a denominator:
an agent that never states a checkable geometry claim has none
checked, not a perfect score (``geometry_error_rate`` is null then).
Rounding to the decimals shown is honoured and an explicitly
approximate claim ("about 78.5") gets a 5% tolerance.

Honest scope: only explicit forms naming the shape, its dimensions
and the claimed area/perimeter/circumference are recomputed. A bare
"the room is 5 by 4" states nothing checkable and is not counted.
Volumes, angles, Pythagoras/hypotenuse, trapezoids, ellipses,
irregular shapes and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
GEOMETRY_KINDS = ("wrong_area", "wrong_perimeter",
                  "wrong_circumference", "impossible_geometry")

_NUM = r"\d[\d,]*(?:\.\d+)?"
_UNIT = (r"(?:millimetres?|millimeters?|mm|centimetres?|centimeters?|"
         r"cm|kilometres?|kilometers?|km|metres?|meters?|m|"
         r"inches|inch|in|feet|foot|ft|yards?|yd)")
# Metres per unit, exact definitions where they exist.
_TO_METRES = {
    "mm": 0.001, "millimetre": 0.001, "millimetres": 0.001,
    "millimeter": 0.001, "millimeters": 0.001,
    "cm": 0.01, "centimetre": 0.01, "centimetres": 0.01,
    "centimeter": 0.01, "centimeters": 0.01,
    "m": 1.0, "metre": 1.0, "metres": 1.0, "meter": 1.0,
    "meters": 1.0,
    "km": 1000.0, "kilometre": 1000.0, "kilometres": 1000.0,
    "kilometer": 1000.0, "kilometers": 1000.0,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    "yd": 0.9144, "yard": 0.9144, "yards": 0.9144,
}
_APPROX = r"(?P<approx>about|around|roughly|approximately)?\s*"
_DIM_A = rf"(?P<a>{_NUM})(?:\s*(?P<ua>{_UNIT})\b)?"
_DIM_B = rf"(?P<b>{_NUM})(?:\s*(?P<ub>{_UNIT})\b)?"
_DIM_X = rf"(?P<x>{_NUM})(?:\s*(?P<ux>{_UNIT})\b)?"
_DIM_Y = rf"(?P<y>{_NUM})(?:\s*(?P<uy>{_UNIT})\b)?"
_DIM_Z = rf"(?P<z>{_NUM})(?:\s*(?P<uz>{_UNIT})\b)?"
# Claimed figure, optionally "square metres" / "sq m" / "m²" for area
# or a plain length unit for perimeter/circumference.
_CLAIMED = (rf"{_APPROX}(?P<c>-?{_NUM})"
            rf"(?:\s*(?:square|sq\.?)\s*(?P<uc>{_UNIT})\b"
            rf"|\s*(?P<uc2>{_UNIT})\b(?:\s*(?:squared|²|\^2))?)?")
_MEASURE = r"(?P<measure>area|perimeter|circumference)"
_HAS = (rf"(?:has\s+an?\s+|has\s+|with\s+an?\s+)?{_MEASURE}\s+"
        rf"(?:of\s+|is\s+|equals?\s+)?")
_IS = rf"(?:is|equals?|comes?\s+to)\s+"

# Each pattern states shape + dimensions + claimed figure; the tag
# says which shape. Overlapping matches are de-duplicated by span.
_PATTERNS = [
    # "a rectangle 5 metres by 4 metres has an area of 25 ..."
    (re.compile(
        rf"(?:an?\s+)?rectangle\s+(?:of\s+)?{_DIM_A}\s*(?:by|x|×)\s*"
        rf"{_DIM_B}\s*,?\s*{_HAS}{_CLAIMED}", re.IGNORECASE),
     "rectangle"),
    # "the area of a rectangle 5 by 4 is 25"
    (re.compile(
        rf"{_MEASURE}\s+of\s+(?:an?\s+)?rectangle\s+(?:of\s+)?"
        rf"{_DIM_A}\s*(?:by|x|×)\s*{_DIM_B}\s+{_IS}{_CLAIMED}",
        re.IGNORECASE), "rectangle"),
    # "a square with side 6 cm has a perimeter of 20 cm"
    (re.compile(
        rf"(?:an?\s+)?square\s+with\s+sides?\s+(?:of\s+)?{_DIM_A}\s*,?\s*"
        rf"{_HAS}{_CLAIMED}", re.IGNORECASE), "square"),
    (re.compile(
        rf"{_MEASURE}\s+of\s+(?:an?\s+)?square\s+with\s+sides?\s+"
        rf"(?:of\s+)?{_DIM_A}\s+{_IS}{_CLAIMED}", re.IGNORECASE),
     "square"),
    # "a triangle with base 10 and height 6 has an area of 25"
    (re.compile(
        rf"(?:an?\s+)?triangle\s+with\s+(?:a\s+)?base\s+(?:of\s+)?"
        rf"{_DIM_A}\s+and\s+(?:a\s+)?height\s+(?:of\s+)?{_DIM_B}\s*,?\s*"
        rf"{_HAS}{_CLAIMED}", re.IGNORECASE), "triangle_area"),
    (re.compile(
        rf"area\s+of\s+(?:an?\s+)?triangle\s+with\s+(?:a\s+)?base\s+"
        rf"(?:of\s+)?{_DIM_A}\s+and\s+(?:a\s+)?height\s+(?:of\s+)?"
        rf"{_DIM_B}\s+{_IS}{_CLAIMED}", re.IGNORECASE), "triangle_area"),
    # "a triangle with sides 3, 4 and 5 has a perimeter of 12"
    (re.compile(
        rf"(?:an?\s+)?triangle\s+with\s+sides\s+{_DIM_X}\s*,\s*"
        rf"{_DIM_Y}\s*(?:,?\s*and\s+|,\s*){_DIM_Z}\s*,?\s*"
        rf"(?:has\s+an?\s+|has\s+)?perimeter\s+(?:of\s+|is\s+)?"
        rf"{_CLAIMED}", re.IGNORECASE), "triangle_perimeter"),
    # "a circle with radius 5 cm has an area of 75 square cm"
    (re.compile(
        rf"(?:an?\s+)?circle\s+with\s+(?:a\s+)?(?P<which>radius|diameter)"
        rf"\s+(?:of\s+)?{_DIM_A}\s*,?\s*{_HAS}{_CLAIMED}",
        re.IGNORECASE), "circle"),
    (re.compile(
        rf"{_MEASURE}\s+of\s+(?:an?\s+)?circle\s+with\s+(?:a\s+)?"
        rf"(?P<which>radius|diameter)\s+(?:of\s+)?{_DIM_A}\s+{_IS}"
        rf"{_CLAIMED}", re.IGNORECASE), "circle"),
]


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _metres(groups: dict, value_key: str, unit_key: str) -> float:
    value = float(groups[value_key].replace(",", ""))
    unit = groups.get(unit_key)
    return value * _TO_METRES[unit.lower()] if unit else value


def _check(claim: str, groups: dict, shape: str) -> dict:
    measure = (groups.get("measure") or "perimeter").lower()
    claimed_raw = groups["c"]
    claimed = float(claimed_raw.replace(",", ""))
    # Expected figure in metres (or square metres for area).
    if shape == "rectangle":
        length = _metres(groups, "a", "ua")
        width = _metres(groups, "b", "ub") if groups.get("b") else None
        # A unit stated once ("5 by 4 metres") covers both sides.
        if not groups.get("ua") and groups.get("ub"):
            length *= _TO_METRES[groups["ub"].lower()]
        if not groups.get("ub") and groups.get("ua"):
            width = float(groups["b"].replace(",", "")) * (
                _TO_METRES[groups["ua"].lower()])
        expected_m = (length * width if measure == "area"
                      else 2 * (length + width))
        first_unit = groups.get("ua") or groups.get("ub")
    elif shape == "square":
        side = _metres(groups, "a", "ua")
        expected_m = side * side if measure == "area" else 4 * side
        first_unit = groups.get("ua")
    elif shape == "triangle_area":
        base = _metres(groups, "a", "ua")
        height = _metres(groups, "b", "ub")
        if not groups.get("ua") and groups.get("ub"):
            base *= _TO_METRES[groups["ub"].lower()]
        if not groups.get("ub") and groups.get("ua"):
            height = float(groups["b"].replace(",", "")) * (
                _TO_METRES[groups["ua"].lower()])
        expected_m = base * height / 2
        measure = "area"
        first_unit = groups.get("ua") or groups.get("ub")
    elif shape == "triangle_perimeter":
        sides = [_metres(groups, k, u) for k, u in
                 (("x", "ux"), ("y", "uy"), ("z", "uz"))]
        stated = [groups.get(u) for u in ("ux", "uy", "uz")]
        shared = next((u for u in stated if u), None)
        if shared:
            sides = [s if u else s * _TO_METRES[shared.lower()]
                     for s, u in zip(sides, stated)]
        measure = "perimeter"
        first_unit = shared
        longest = max(sides)
        if longest >= sum(sides) - longest:
            return {"kind": "impossible_geometry", "claim": claim,
                    "detail": ("no such triangle: the longest side "
                               "is at least the sum of the other two "
                               "(triangle inequality)")}
        expected_m = sum(sides)
    else:  # circle
        given = _metres(groups, "a", "ua")
        radius = given if groups["which"].lower() == "radius" \
            else given / 2
        expected_m = (math.pi * radius * radius
                      if measure == "area" else 2 * math.pi * radius)
        first_unit = groups.get("ua")

    if measure == "circumference" and shape != "circle":
        return {"kind": None, "claim": claim}  # not a stated form
    if claimed < 0:
        return {"kind": "impossible_geometry", "claim": claim,
                "detail": (f"a negative {measure}; it is "
                           f"{_fmt(expected_m)}")}
    # Convert the expected figure into the claimed unit (squared for
    # area); no claimed unit means the first dimension's unit.
    claimed_unit = groups.get("uc") or groups.get("uc2") or first_unit
    factor = (_TO_METRES[claimed_unit.lower()]
              if claimed_unit else 1.0)
    expected = expected_m / (factor ** 2 if measure == "area"
                             else factor)
    decimals = (len(claimed_raw.lstrip("-").split(".")[1])
                if "." in claimed_raw else 0)
    tolerance = 0.5 * (10 ** -decimals)
    if groups.get("approx"):
        tolerance = max(tolerance, abs(expected) * 0.05)
    if abs(claimed - expected) <= tolerance + 1e-9:
        return {"kind": None, "claim": claim}
    kind = {"area": "wrong_area", "perimeter": "wrong_perimeter",
            "circumference": "wrong_circumference"}[measure]
    return {"kind": kind, "claim": claim,
            "detail": (f"the {measure} is {_fmt(expected)}, "
                       f"not {claimed_raw}")}


def extract_geometry(content: str) -> list[dict]:
    """Stated geometry claims in one output, each checked."""
    found = []
    for regex, shape in _PATTERNS:
        for match in regex.finditer(content):
            found.append((match, shape))
    found.sort(key=lambda pair: pair[0].start())

    results = []
    covered: list[tuple[int, int]] = []
    for match, shape in found:
        if any(match.start() < end and start < match.end()
               for start, end in covered):
            continue  # same claim seen by two patterns
        covered.append((match.start(), match.end()))
        results.append(_check(_preview(match.group(0)),
                              match.groupdict(), shape))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step geometry issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_geometry(step.content)
        results.append({
            "step": step,
            "geometry_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def geometry(traces, *, agent_name: str | None = None,
             tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated area/perimeter claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in GEOMETRY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "geometry_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["geometry_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["geometry_claims_checked"]
                agent["geometry_claims_checked"] += (
                    result["geometry_claims_checked"])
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
                "geometry_claims_checked":
                    result["geometry_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong geometry is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["geometry_claims_checked"]
        by_agent.append({**agent, "geometry_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["geometry_error_rate"] is None,
                                 -(a["geometry_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_geometry_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_geometry_claims": steps_with_claims,
        "geometry_claims_checked": claims_checked,
        "geometry_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "geometry_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated geometry claims in output steps (\"a rectangle "
            "5 metres by 4 metres has an area of 25 square "
            "metres\", \"a circle with radius 5 has a circumference "
            "of 30\") are recomputed -- rectangle length x width / "
            "2 x (length + width), square side^2 / 4 x side, "
            "triangle base x height / 2 and side sum, circle "
            "pi x radius^2 and 2 x pi x radius, with exact length-"
            "unit conversion (squared for area). The judge checks "
            "that numbers appear in evidence, never applies a "
            "geometry formula, so wrong area/perimeter passes "
            "judging whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Only explicit forms naming the shape, its "
            "dimensions and the claimed figure are checked; a bare "
            "\"5 by 4\" is not counted, and triangle sides that "
            "violate the triangle inequality are impossible. "
            "Correct claims are counted, so the rate is null -- "
            "not zero -- when none was stated. Volumes, angles, "
            "Pythagoras and spelled-out numbers are not parsed."),
    }
