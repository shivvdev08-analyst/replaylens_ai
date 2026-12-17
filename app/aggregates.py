"""Aggregate audit: grounded numbers, wrong summary statistic.

The judge checks whether an answer's numbers appear in the evidence.
It never summarises a list. So "the average of the scores 10, 20 and
90 points is 30 points" passes judging whenever 30 is grounded
somewhere -- even though the average is 40. The same shape covers a
wrong median, mode, total, maximum or minimum of a stated list.

This audit extracts stated aggregates from output steps and
recomputes them, converting units with the same exact factors as
the unit-conversion audit:

- ``wrong_average`` -- mean of the list is not the claimed value.
- ``wrong_median`` -- middle value (mean of the two middle values
  for an even-length list) is not the claimed value.
- ``wrong_mode`` -- claimed mode is not a most-frequent value, or
  no value repeats so there is no mode. Tied modes are all accepted.
- ``wrong_total`` -- sum of the list is not the claimed value.
- ``wrong_maximum`` / ``wrong_minimum`` -- largest/smallest of the
  list is not the claimed value.
- ``incompatible_units`` -- list and claimed value measure
  different things ("average of 5 kg and 10 kg is 7 km").

Correct aggregates are counted too, so the error rate has a
denominator: an agent that never states one has none checked, not a
perfect score (``aggregate_error_rate`` is null then).

Honest scope: only the explicit form "<statistic> of <list> is
<value>" with at least two listed numbers is recomputed; a bare
"the average is 30" states no list, so there is nothing to check
against and it is not counted. Spelled-out numbers are not parsed.
Rounding to the claimed decimals is honoured (average 33.33 for
100/3 is clean), about/roughly widens the tolerance to 5%. A unit
stated once at the end of the list ("10, 20 and 90 minutes") is
inherited by the bare items; a bare claimed value next to a unit
list is ambiguous and skipped.
"""
from __future__ import annotations

import re
from collections import Counter
from statistics import median

from .models import StepType
from .unit_conversions import _UNITS, _UNIT_ALT, _expected

_PREVIEW_CHARS = 160
AGGREGATE_KINDS = ("wrong_average", "wrong_median", "wrong_mode",
                   "wrong_total", "wrong_maximum", "wrong_minimum",
                   "incompatible_units")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|approximately|approx\.?|roughly|around|nearly|almost|~|≈)"
# One quantity: number, optional % / unit / bare noun (never the
# copula or "and", which would swallow the claim's grammar).
_QTY = (rf"{_NUM}(?:\s*(?:%|{_UNIT_ALT}(?![a-z/])"
        rf"|(?!(?:is|was|are|were|equals?|and)\b)[a-z][a-z-]{{1,20}}))?")
_LIST = rf"{_QTY}(?:\s*,\s*{_QTY})*(?:\s*,?\s+and\s+{_QTY})?"
_OPS = {
    "average": "wrong_average", "mean": "wrong_average",
    "median": "wrong_median", "mode": "wrong_mode",
    "sum": "wrong_total", "total": "wrong_total",
    "maximum": "wrong_maximum", "largest": "wrong_maximum",
    "highest": "wrong_maximum", "greatest": "wrong_maximum",
    "minimum": "wrong_minimum", "smallest": "wrong_minimum",
    "lowest": "wrong_minimum", "least": "wrong_minimum",
}
_CLAIM_RE = re.compile(
    r"\b(?P<op>" + "|".join(_OPS) + r")(?:\s+value)?\s+of\s+"
    r"(?:the\s+)?(?:scores?|values?|numbers?|results?|amounts?|"
    r"prices?|ages?|weights?|lengths?|items?|entries)?\s*"
    rf"(?P<list>{_LIST})"
    r"\s+(?:is|was|equals?|=)\s+"
    rf"(?P<approx>{_APPROX}\s+)?(?P<claimed>{_QTY})",
    re.IGNORECASE)
_ITEM_RE = re.compile(
    rf"(?P<v>{_NUM})(?:\s*(?:(?P<pct>%)"
    rf"|(?P<u>{_UNIT_ALT})(?![a-z/])"
    rf"|(?P<noun>(?!(?:is|was|are|were|equals?|and)\b)"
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


def _parse_list(text: str):
    parts = re.split(r"\s*,\s*|\s+and\s+", text.strip())
    items = [_parse_qty(part) for part in parts if part.strip()]
    if len(items) < 2 or any(item is None for item in items):
        return None
    return items


def _normalise(items, claimed):
    """List values and claimed value in one unit.

    Returns (values, claimed_value, label_unit) or None to skip;
    ValueError for incompatible units."""
    claimed_value, claimed_unit, claimed_noun, _ = claimed
    units = {unit for _, unit, _, _ in items if unit}
    nouns = {noun.rstrip("s") for _, _, noun, _ in items if noun}
    if len(nouns) > 1:
        return None  # different bare nouns: not one quantity
    if units:
        if not claimed_unit:
            return None  # bare claim, unit list: ambiguous
        if "%" in units or claimed_unit == "%":
            if units != {"%"} or claimed_unit != "%":
                raise ValueError(
                    "percent and non-percent values cannot be "
                    "summarised together")
            return [v for v, _, _, _ in items], claimed_value, "%"
        values = []
        for value, unit, noun, _ in items:
            # A bare item inherits the list's unit only when the
            # list states exactly one ("10, 20 and 90 minutes").
            effective = unit or (next(iter(units))
                                 if len(units) == 1 and not noun
                                 else None)
            if effective is None:
                return None
            converted = _expected(value, effective, claimed_unit)
            if converted is None:
                raise ValueError(
                    f"{effective} measures {_UNITS[effective][0]} "
                    f"and the claimed value is in {claimed_unit} "
                    f"({_UNITS[claimed_unit][0]}); they cannot be "
                    "summarised together")
            values.append(converted)
        return values, claimed_value, claimed_unit
    if claimed_unit:
        return None  # unit claim, bare list: ambiguous
    noun = next(iter(nouns)) if nouns else None
    if (claimed_noun and noun
            and claimed_noun.rstrip("s") != noun):
        return None
    return ([v for v, _, _, _ in items], claimed_value,
            claimed_noun or noun)


def _label(value, unit_or_noun):
    return f"{value:g} {unit_or_noun}".strip() if unit_or_noun \
        else f"{value:g}"


def extract_aggregates(content: str) -> list[dict]:
    """Stated aggregates in one output, each checked."""
    results = []
    for match in _CLAIM_RE.finditer(content):
        items = _parse_list(match.group("list"))
        claimed = _parse_qty(match.group("claimed"))
        if items is None or claimed is None:
            continue
        op = match.group("op").lower()
        kind = _OPS[op]
        claim = _preview(match.group(0))
        try:
            normalised = _normalise(items, claimed)
        except ValueError as exc:
            results.append({"kind": "incompatible_units",
                            "claim": claim, "detail": str(exc)})
            continue
        if normalised is None:
            continue
        values, claimed_value, label_unit = normalised
        if op in ("average", "mean"):
            expected = sum(values) / len(values)
            expected_set = [expected]
        elif op == "median":
            expected = float(median(values))
            expected_set = [expected]
        elif op == "mode":
            counts = Counter(values)
            top = max(counts.values())
            expected_set = sorted(
                v for v, c in counts.items() if c == top) \
                if top > 1 else []
            expected = expected_set[0] if expected_set else None
        elif op in ("sum", "total"):
            expected = sum(values)
            expected_set = [expected]
        elif kind == "wrong_maximum":
            expected = max(values)
            expected_set = [expected]
        else:
            expected = min(values)
            expected_set = [expected]
        # Rounding to the claimed decimals is honoured; 1% floor,
        # about/roughly widens to 5%.
        tolerance = max(0.5 * 10 ** -claimed[3],
                        0.01 * abs(claimed_value), 1e-9)
        if match.group("approx"):
            tolerance = max(tolerance, 0.05 * abs(claimed_value))
        if any(abs(claimed_value - e) <= tolerance
               for e in expected_set):
            results.append({"kind": None, "claim": claim})
            continue
        if op == "mode" and not expected_set:
            detail = ("no value in the list repeats, so there is "
                      "no mode")
        elif op == "mode":
            detail = ("the mode of the list is "
                      + " or ".join(_label(round(e, 4), label_unit)
                                    for e in expected_set)
                      + f", not {_label(claimed_value, label_unit)}")
        else:
            detail = (f"the {op} of the list is "
                      f"{_label(round(expected, 4), label_unit)}, "
                      f"not {_label(claimed_value, label_unit)}")
        results.append({"kind": kind, "claim": claim,
                        "detail": detail})
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step aggregate issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_aggregates(step.content)
        results.append({
            "step": step,
            "aggregates_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def aggregates(traces, *, agent_name: str | None = None,
               tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated aggregates."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_aggregates = 0
    aggregates_checked = 0
    by_kind = {kind: 0 for kind in AGGREGATE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "aggregates_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["aggregates_checked"]:
                steps_with_aggregates += 1
                aggregates_checked += result["aggregates_checked"]
                agent["aggregates_checked"] += \
                    result["aggregates_checked"]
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
                "aggregates_checked": result["aggregates_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"]
                                 for i in result["issues"]}),
                # Passed judging with a wrong aggregate is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["aggregates_checked"]
        by_agent.append({**agent, "aggregate_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["aggregate_error_rate"] is None,
                                 -(a["aggregate_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif aggregates_checked == 0:
        verdict = "no_aggregates"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_aggregates": steps_with_aggregates,
        "aggregates_checked": aggregates_checked,
        "aggregates_correct": aggregates_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "aggregate_error_rate": (
            round(total_errors / aggregates_checked, 3)
            if aggregates_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated aggregates in output steps (\"the average of "
            "10, 20 and 90 is 30\", a median/mode/total/maximum/"
            "minimum of a listed set) are recomputed, converting "
            "units with exact factors. The judge checks that "
            "numbers appear in evidence, never how they summarise, "
            "so a wrong aggregate passes judging whenever the "
            "numbers are grounded -- judge_passed=true on a worst "
            "step is exactly that case. Only the explicit "
            "\"<statistic> of <list> is <value>\" form is checked; "
            "a bare \"the average is 30\" states no list and is "
            "not counted. Correct aggregates are counted, so the "
            "rate is null -- not zero -- when none was stated. "
            "Rounding to the claimed decimals is honoured; "
            "spelled-out numbers are not parsed."),
    }
