"""Difference audit: grounded numbers, wrong gap between them.

The judge checks whether an answer's numbers appear in the evidence.
It never subtracts them. So "the difference between 100 seats and
60 seats is 30 seats" passes judging whenever 30 is grounded
somewhere -- even though the difference is 40. The same shape covers
"100 seats is 30 seats more than 60 seats" and "60 seats is 30 seats
fewer than 100 seats". The comparison audit checks which side is
bigger and by what ratio; it never checks by how much in absolute
terms.

This audit extracts stated differences from output steps and
recomputes them, converting units with the same exact factors as
the unit-conversion audit:

- ``wrong_difference`` -- "difference/gap between A and B is D"
  where |A - B| is not D (order of A and B does not matter).
- ``wrong_excess`` -- "A is D more/greater/higher than B" or
  "A exceeds B by D" where A - B is not D. Claiming an excess
  when A is actually smaller counts, even if the magnitude is
  right: direction is part of the claim.
- ``wrong_shortfall`` -- "A is D less/fewer/lower than B" or
  "A falls short of B by D" where B - A is not D.
- ``incompatible_units`` -- the sides measure different things
  ("difference between 5 kg and 10 km is 5 kg").

Correct differences are counted too, so the error rate has a
denominator: an agent that never states one has none checked, not a
perfect score (``difference_error_rate`` is null then).

Honest scope: only explicit forms with both sides and the claimed
gap stated are recomputed; a bare "30 seats more" states no sides
and is not counted. Percent sides accept a claimed gap in "%" or
"percentage points" (the same number). Rounding to the claimed
decimals is honoured, about/roughly widens tolerance to 5%. A bare
side or bare gap next to unit quantities is ambiguous and skipped,
as are sides with different bare nouns ("100 seats vs 60 tables").
Spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType
from .unit_conversions import _UNITS, _UNIT_ALT, _expected

_PREVIEW_CHARS = 160
DIFFERENCE_KINDS = ("wrong_difference", "wrong_excess",
                    "wrong_shortfall", "incompatible_units")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|approximately|approx\.?|roughly|around|nearly|almost|~|≈)"
# One quantity: number, optional % / percentage points / unit / bare
# noun (never the grammar words, which would swallow the claim).
_QTY = (rf"{_NUM}(?:\s*(?:%|percentage\s+points?|(?:{_UNIT_ALT})(?![a-z/])"
        rf"|(?!(?:is|was|are|were|and|more|less|fewer|greater|higher|"
        rf"lower|larger|smaller|than|by|between)\b)[a-z][a-z-]{{1,20}}))?")
_MORE = r"(?:more|greater|higher|larger|bigger|heavier|longer|older)"
_LESS = r"(?:less|fewer|lower|smaller|shorter|lighter|younger)"
_BETWEEN_RE = re.compile(
    r"\b(?:difference|gap)\s+between\s+"
    rf"(?P<a>{_QTY})\s+and\s+(?P<b>{_QTY})"
    r"\s+(?:is|was|equals?|=)\s+"
    rf"(?P<approx>{_APPROX}\s+)?(?P<d>{_QTY})",
    re.IGNORECASE)
_GAP_OF_RE = re.compile(
    r"\b(?:difference|gap)\s+of\s+"
    rf"(?P<approx>{_APPROX}\s+)?(?P<d>{_QTY})"
    rf"\s+between\s+(?P<a>{_QTY})\s+and\s+(?P<b>{_QTY})",
    re.IGNORECASE)
_THAN_RE = re.compile(
    rf"(?P<a>{_QTY})\s+(?:is|was)\s+"
    rf"(?P<approx>{_APPROX}\s+)?(?P<d>{_QTY})\s+"
    rf"(?P<dir>{_MORE}|{_LESS})\s+than\s+(?P<b>{_QTY})",
    re.IGNORECASE)
_EXCEEDS_RE = re.compile(
    rf"(?P<a>{_QTY})\s+exceeds\s+(?P<b>{_QTY})\s+by\s+"
    rf"(?P<approx>{_APPROX}\s+)?(?P<d>{_QTY})",
    re.IGNORECASE)
_SHORT_RE = re.compile(
    rf"(?P<a>{_QTY})\s+(?:falls?\s+short\s+of|is\s+short\s+of)\s+"
    rf"(?P<b>{_QTY})\s+by\s+"
    rf"(?P<approx>{_APPROX}\s+)?(?P<d>{_QTY})",
    re.IGNORECASE)
_ITEM_RE = re.compile(
    rf"(?P<v>{_NUM})(?:\s*(?:(?P<pct>%|percentage\s+points?)"
    rf"|(?P<u>(?:{_UNIT_ALT}))(?![a-z/])"
    rf"|(?P<noun>(?!(?:is|was|are|were|and|more|less|fewer|greater|"
    rf"higher|lower|larger|smaller|than|by|between)\b)"
    r"[a-z][a-z-]{1,20})))?", re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _parse_qty(text: str):
    match = _ITEM_RE.fullmatch(text.strip())
    if not match:
        return None
    value = float(match.group("v").replace(",", ""))
    unit = "%" if match.group("pct") else (
        (match.group("u") or "").lower() or None)
    noun = (match.group("noun") or "").lower() or None
    decimals = (len(match.group("v").split(".")[1])
                if "." in match.group("v") else 0)
    return value, unit, noun, decimals


def _normalise(a, b, d):
    """A, B and claimed gap in the gap's unit.

    Returns (a_value, b_value, gap_value, label_unit) or None to
    skip; ValueError for incompatible units."""
    quantities = (a, b, d)
    units = {unit for _, unit, _, _ in quantities if unit}
    nouns = {noun.rstrip("s") for _, _, noun, _ in quantities if noun}
    if len(nouns) > 1:
        return None  # different bare nouns: not one quantity
    if units:
        if not d[1]:
            return None  # bare gap, unit sides: ambiguous
        if "%" in units or d[1] == "%":
            if units != {"%"}:
                raise ValueError(
                    "percent and non-percent values have no "
                    "difference")
            if not a[1] or not b[1]:
                return None
            return a[0], b[0], d[0], "%"
        values = []
        for value, unit, noun, _ in (a, b):
            if not unit:
                return None  # bare side, unit gap: ambiguous
            converted = _expected(value, unit, d[1])
            if converted is None:
                raise ValueError(
                    f"{unit} measures {_UNITS[unit][0]} and the "
                    f"claimed gap is in {d[1]} "
                    f"({_UNITS[d[1]][0]}); they have no difference")
            values.append(converted)
        return values[0], values[1], d[0], d[1]
    label = d[2] or a[2] or b[2]
    return a[0], b[0], d[0], label


def _label(value, unit_or_noun):
    return f"{value:g} {unit_or_noun}".strip() if unit_or_noun \
        else f"{value:g}"


def extract_differences(content: str) -> list[dict]:
    """Stated differences in one output, each checked."""
    # (match, kind, signed) -- signed claims keep direction:
    # excess expects A-B, shortfall expects B-A, between is absolute.
    found = []
    for match in _BETWEEN_RE.finditer(content):
        found.append((match, "wrong_difference"))
    for match in _GAP_OF_RE.finditer(content):
        found.append((match, "wrong_difference"))
    for match in _THAN_RE.finditer(content):
        kind = ("wrong_excess"
                if re.fullmatch(_MORE, match.group("dir"),
                                re.IGNORECASE)
                else "wrong_shortfall")
        found.append((match, kind))
    for match in _EXCEEDS_RE.finditer(content):
        found.append((match, "wrong_excess"))
    for match in _SHORT_RE.finditer(content):
        found.append((match, "wrong_shortfall"))
    found.sort(key=lambda item: item[0].start())

    results = []
    for match, kind in found:
        a = _parse_qty(match.group("a"))
        b = _parse_qty(match.group("b"))
        d = _parse_qty(match.group("d"))
        if a is None or b is None or d is None:
            continue
        claim = _preview(match.group(0))
        try:
            normalised = _normalise(a, b, d)
        except ValueError as exc:
            results.append({"kind": "incompatible_units",
                            "claim": claim, "detail": str(exc)})
            continue
        if normalised is None:
            continue
        a_value, b_value, gap, label_unit = normalised
        if kind == "wrong_difference":
            expected = abs(a_value - b_value)
        elif kind == "wrong_excess":
            expected = a_value - b_value
        else:
            expected = b_value - a_value
        # Rounding to the claimed decimals is honoured; 1% floor,
        # about/roughly widens to 5%.
        tolerance = max(0.5 * 10 ** -d[3], 0.01 * abs(gap), 1e-9)
        if match.group("approx"):
            tolerance = max(tolerance, 0.05 * abs(gap))
        if abs(gap - expected) <= tolerance:
            results.append({"kind": None, "claim": claim})
            continue
        if expected < 0:
            detail = ("the direction is reversed: the actual gap "
                      f"the other way is "
                      f"{_label(round(-expected, 4), label_unit)}, "
                      f"not {_label(gap, label_unit)}")
        else:
            detail = (f"the actual difference is "
                      f"{_label(round(expected, 4), label_unit)}, "
                      f"not {_label(gap, label_unit)}")
        results.append({"kind": kind, "claim": claim,
                        "detail": detail})
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step difference issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_differences(step.content)
        results.append({
            "step": step,
            "differences_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def differences(traces, *, agent_name: str | None = None,
                tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated differences."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_differences = 0
    differences_checked = 0
    by_kind = {kind: 0 for kind in DIFFERENCE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "differences_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["differences_checked"]:
                steps_with_differences += 1
                differences_checked += result["differences_checked"]
                agent["differences_checked"] += \
                    result["differences_checked"]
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
                "differences_checked": result["differences_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"]
                                 for i in result["issues"]}),
                # Passed judging with a wrong difference is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["differences_checked"]
        by_agent.append({**agent, "difference_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["difference_error_rate"] is None,
                                 -(a["difference_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif differences_checked == 0:
        verdict = "no_differences"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_differences": steps_with_differences,
        "differences_checked": differences_checked,
        "differences_correct": differences_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "difference_error_rate": (
            round(total_errors / differences_checked, 3)
            if differences_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated differences in output steps (\"the difference "
            "between 100 seats and 60 seats is 30 seats\", \"100 is "
            "30 more than 60\", \"60 falls short of 100 by 30\") are "
            "recomputed, converting units with exact factors. The "
            "judge checks that numbers appear in evidence, never "
            "the gap between them, so a wrong difference passes "
            "judging whenever the numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Direction is part of an excess/shortfall claim: "
            "claiming more when actually smaller counts even with "
            "the right magnitude. Only explicit forms stating both "
            "sides and the gap are checked; a bare \"30 more\" is "
            "not counted. Correct differences are counted, so the "
            "rate is null -- not zero -- when none was stated. "
            "Rounding to the claimed decimals is honoured; "
            "spelled-out numbers are not parsed."),
    }
