"""Journey audit: grounded numbers, wrong speed/distance/time maths.

The judge checks whether an answer's numbers appear in the evidence.
It never divides distance by speed. So "travelling 120 km at
40 km/h takes 2 hours" passes judging whenever 120, 40 and 2 are
grounded somewhere -- even though 120 / 40 is 3 hours. The
unit-conversion audit recomputes stated conversions ("60 mph is
100 km/h") and the clock-time audit recomputes spans between clock
times; neither recomputes the speed-distance-time triangle, which
is exactly the arithmetic a reader plans a journey around.

This audit extracts stated journey claims from output steps and
recomputes them (distance = speed x time, in metres/seconds):

- ``wrong_journey_time`` -- "120 km at 40 km/h takes 2 hours"
  (3 hours).
- ``wrong_journey_distance`` -- "at 40 km/h for 3 hours covers
  100 km" (120 km).
- ``wrong_journey_speed`` -- "120 km in 3 hours is 30 km/h"
  (40 km/h); also stated as an average speed.
- ``impossible_journey`` -- a zero speed covering a nonzero
  distance, or a nonzero distance in zero time: no such journey
  exists.

Correct claims are counted too, so the error rate has a denominator:
an agent that never states a checkable journey has none checked,
not a perfect score (``journey_error_rate`` is null then). Rounding
to the decimals shown is honoured ("100 km at 30 km/h takes
3.33 hours" is clean) and an explicitly approximate claim
("about 3 hours") gets a 5% tolerance. Mixed units convert with
exact factors (1 mile = 1609.344 m), so "60 miles at 30 mph takes
2 hours" and "100 km at 25 m/s takes 4000 seconds" both check.

Honest scope: only explicit forms stating two of distance/speed/
time plus the claimed third are recomputed; a bare "the trip is
120 km" or "drive at 40 km/h" states nothing checkable and is not
counted. Acceleration, stops, spelled-out numbers and compound
claimed times ("1 hour 30 minutes" as the claim) are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
JOURNEY_KINDS = ("wrong_journey_time", "wrong_journey_distance",
                 "wrong_journey_speed", "impossible_journey")

_NUM = r"\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?P<approx>about|around|roughly|approximately)?\s*"

# Unit -> factor to base (metres, metres/second, seconds). Longest
# spellings first so "km/h" wins over "km" and "minutes" over "m".
_DIST_UNITS = {
    "kilometres": 1000.0, "kilometers": 1000.0,
    "kilometre": 1000.0, "kilometer": 1000.0, "km": 1000.0,
    "miles": 1609.344, "mile": 1609.344, "mi": 1609.344,
    "metres": 1.0, "meters": 1.0, "metre": 1.0, "meter": 1.0,
    "m": 1.0, "cm": 0.01,
}
_SPEED_UNITS = {
    "kilometres per hour": 1000 / 3600,
    "kilometers per hour": 1000 / 3600,
    "km/h": 1000 / 3600, "kmh": 1000 / 3600, "kmph": 1000 / 3600,
    "miles per hour": 1609.344 / 3600, "mph": 1609.344 / 3600,
    "metres per second": 1.0, "meters per second": 1.0,
    "m/s": 1.0,
}
_TIME_UNITS = {
    "hours": 3600.0, "hour": 3600.0, "hrs": 3600.0, "hr": 3600.0,
    "h": 3600.0, "minutes": 60.0, "minute": 60.0, "mins": 60.0,
    "min": 60.0, "seconds": 1.0, "second": 1.0, "secs": 1.0,
    "sec": 1.0, "s": 1.0,
}


def _unit_alt(units: dict) -> str:
    return "|".join(re.escape(u) for u in
                    sorted(units, key=len, reverse=True))


def _qty(prefix: str, units: dict) -> str:
    return (rf"(?P<{prefix}>{_NUM})\s*"
            rf"(?P<{prefix}u>{_unit_alt(units)})\b")


_DIST = _qty("d", _DIST_UNITS)
_SPEED = _qty("v", _SPEED_UNITS)
_TIME = _qty("t", _TIME_UNITS)

# "120 km at 40 km/h takes 2 hours"
_TIME_RE = re.compile(
    rf"{_DIST}\s+at\s+{_SPEED}\s*,?\s*"
    rf"(?:takes?|took|is|lasts?|needs?)\s+{_APPROX}{_qty('c', _TIME_UNITS)}",
    re.IGNORECASE)
# "at 40 km/h for 3 hours covers 120 km"
_DISTANCE_RE = re.compile(
    rf"(?:at\s+)?{_SPEED}\s+for\s+{_TIME}\s*,?\s*"
    rf"(?:[a-z]+\s+){{0,3}}?(?:covers?|travels?|goes|gets?|is|equals?)\s+"
    rf"{_APPROX}{_qty('c', _DIST_UNITS)}",
    re.IGNORECASE)
# "120 km in 3 hours is 40 km/h" / "... is an average speed of 40 km/h"
_SPEED_RE = re.compile(
    rf"{_DIST}\s+in\s+{_TIME}\s*,?\s*"
    rf"(?:is|was|means|gives?|equals?)\s+"
    rf"(?:an?\s+)?(?:average\s+)?(?:speed\s+of\s+)?"
    rf"{_APPROX}{_qty('c', _SPEED_UNITS)}",
    re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _base(groups: dict, prefix: str, units: dict) -> float:
    return (float(groups[prefix].replace(",", ""))
            * units[groups[prefix + "u"].lower()])


def _fmt(value: float) -> str:
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def _check(claim: str, groups: dict, kind: str, expected_base: float,
           claimed_units: dict, label: str) -> dict:
    claimed_raw = groups["c"]
    claimed_unit = groups["cu"].lower()
    factor = claimed_units[claimed_unit]
    claimed_base = float(claimed_raw.replace(",", "")) * factor
    decimals = (len(claimed_raw.split(".")[1])
                if "." in claimed_raw else 0)
    tolerance = 0.5 * (10 ** -decimals) * factor
    if groups.get("approx"):
        tolerance = max(tolerance, abs(expected_base) * 0.05)
    if abs(claimed_base - expected_base) <= tolerance + 1e-9:
        return {"kind": None, "claim": claim}
    expected_shown = _fmt(expected_base / factor)
    return {"kind": kind, "claim": claim,
            "detail": (f"{label} is {expected_shown} {claimed_unit}, "
                       f"not {claimed_raw} {claimed_unit}")}


def _impossible(claim: str, detail: str) -> dict:
    return {"kind": "impossible_journey", "claim": claim,
            "detail": detail}


def extract_journeys(content: str) -> list[dict]:
    """Stated journey claims in one output, each checked."""
    found = []
    for regex in (_TIME_RE, _DISTANCE_RE, _SPEED_RE):
        for match in regex.finditer(content):
            found.append((regex, match))
    found.sort(key=lambda pair: pair[1].start())

    results = []
    covered: list[tuple[int, int]] = []
    for regex, match in found:
        if any(match.start() < end and start < match.end()
               for start, end in covered):
            continue  # same claim seen by two patterns
        claim = _preview(match.group(0))
        g = match.groupdict()
        if regex is _TIME_RE:
            distance = _base(g, "d", _DIST_UNITS)
            speed = _base(g, "v", _SPEED_UNITS)
            if speed == 0 and distance > 0:
                result = _impossible(
                    claim, "a speed of 0 never covers a distance")
            elif distance == 0:
                result = _check(claim, g, "wrong_journey_time", 0.0,
                                _TIME_UNITS, "0 distance")
            else:
                result = _check(
                    claim, g, "wrong_journey_time", distance / speed,
                    _TIME_UNITS,
                    f"{g['d']} {g['du'].lower()} at "
                    f"{g['v']} {g['vu'].lower()}")
        elif regex is _DISTANCE_RE:
            speed = _base(g, "v", _SPEED_UNITS)
            time = _base(g, "t", _TIME_UNITS)
            result = _check(
                claim, g, "wrong_journey_distance", speed * time,
                _DIST_UNITS,
                f"{g['v']} {g['vu'].lower()} for "
                f"{g['t']} {g['tu'].lower()}")
        else:
            distance = _base(g, "d", _DIST_UNITS)
            time = _base(g, "t", _TIME_UNITS)
            if time == 0 and distance > 0:
                result = _impossible(
                    claim, "a nonzero distance in zero time has "
                           "no finite speed")
            else:
                expected = distance / time if time else 0.0
                result = _check(
                    claim, g, "wrong_journey_speed", expected,
                    _SPEED_UNITS,
                    f"{g['d']} {g['du'].lower()} in "
                    f"{g['t']} {g['tu'].lower()}")
        covered.append((match.start(), match.end()))
        results.append(result)
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step journey issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_journeys(step.content)
        results.append({
            "step": step,
            "journeys_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def journeys(traces, *, agent_name: str | None = None,
             tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated journey claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_journeys = 0
    journeys_checked = 0
    by_kind = {kind: 0 for kind in JOURNEY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "journeys_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["journeys_checked"]:
                steps_with_journeys += 1
                journeys_checked += result["journeys_checked"]
                agent["journeys_checked"] += result["journeys_checked"]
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
                "journeys_checked": result["journeys_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with a wrong journey is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["journeys_checked"]
        by_agent.append({**agent, "journey_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["journey_error_rate"] is None,
                                 -(a["journey_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif journeys_checked == 0:
        verdict = "no_journeys"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_journeys": steps_with_journeys,
        "journeys_checked": journeys_checked,
        "journeys_correct": journeys_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "journey_error_rate": (
            round(total_errors / journeys_checked, 3)
            if journeys_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated journey claims in output steps (\"120 km at "
            "40 km/h takes 2 hours\", \"at 40 km/h for 3 hours "
            "covers 100 km\", \"120 km in 3 hours is 30 km/h\") are "
            "recomputed as distance = speed x time with exact unit "
            "conversion. The judge checks that numbers appear in "
            "evidence, never divides distance by speed, so a wrong "
            "journey time passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst step is "
            "exactly that case. Only explicit forms stating two of "
            "distance/speed/time plus the claimed third are "
            "checked; a bare distance or speed is not counted. "
            "Correct claims are counted, so the rate is null -- "
            "not zero -- when none was stated. Acceleration, "
            "stops and spelled-out numbers are not parsed."),
    }
