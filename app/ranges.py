"""Range audit: grounded numbers, wrong interval.

The judge checks whether an answer's numbers appear in the evidence.
It never places them in an interval. So "the plan includes 15 seats,
which is between 20 and 30 seats" passes judging whenever all three
numbers are grounded -- even though 15 is outside the range. The same
shape covers bounds stated high-to-low ("a range of 30 to 20"), a
wrong width ("20 to 30, a span of 15") and a wrong midpoint.

This audit extracts stated ranges from output steps and recomputes
them, converting units with the same exact factors as the
unit-conversion audit:

- ``wrong_membership`` -- "X is between/within/inside A and B" (or
  "outside", "not between") where X actually falls on the other side.
  Between/within is inclusive; "strictly between" excludes the ends.
- ``reversed_range`` -- bounds stated high-to-low in range framing
  ("a range of 30 to 20", "between 30 and 20"). A bare "from 30 to
  20" is not flagged: that is how a decrease is stated.
- ``wrong_span`` -- "range of A to B, a span of C" where C is not
  B - A (about/roughly widens the tolerance).
- ``wrong_midpoint`` -- "the midpoint of A and B is C" where C is
  not (A + B) / 2.
- ``incompatible_units`` -- the value and the bounds measure
  different things ("15 kg is between 20 and 30 km").

Correct ranges are counted too, so the error rate has a denominator:
an agent that never states a range has no ranges checked, not a
perfect score (``range_error_rate`` is null then).

Honest scope: explicit numbers only, spelled-out numbers are not
parsed. A bare value next to unit bounds (or the reverse) is
ambiguous and skipped; a unit stated on one bound is inherited by
the other ("between 20 and 30 seats"). "Difference/choose between
A and B" is not a range and is skipped. Date and time ranges
("9 to 5", "Dec 17-18") are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType
from .unit_conversions import _UNITS, _UNIT_ALT, _expected

_PREVIEW_CHARS = 160
RANGE_KINDS = ("wrong_membership", "reversed_range", "wrong_span",
               "wrong_midpoint", "incompatible_units")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|approximately|approx\.?|roughly|around|nearly|almost|~|≈)"
# One quantity: number, optional % / unit, optional bare noun.
def _qty(n):
    return (rf"(?P<v{n}>{_NUM})\s*(?:(?P<pct{n}>%)"
            rf"|(?P<u{n}>{_UNIT_ALT})(?![a-z/])"
            rf"|(?P<noun{n}>[a-z][a-z-]{{1,20}}))?")
_STOP_NOUNS = {"is", "was", "are", "were", "than", "the", "a", "an",
               "and", "or", "of", "to", "in", "on", "at", "by",
               "range", "span"}
_SEP = r"(?:\s+and\s+|\s+to\s+|\s*[-–—]\s*)"

_MEMBERSHIP_RE = re.compile(
    _qty(0) +
    r"(?:,?\s+which)?\s+(?:is|was|are|were|falls?|lies|sits|comes)\s+"
    r"(?P<neg>not\s+)?(?P<strict>strictly\s+)?"
    r"(?:(?P<inside>between|within|inside)\s+"
    r"|(?P<outside>outside)\s+(?:the\s+range\s+|the\s+)?)"
    + _qty(1) + _SEP + _qty(2), re.IGNORECASE)
_IN_RANGE_RE = re.compile(
    _qty(0) +
    r"\s+(?:is|was|falls?|lies|sits|comes)\s+"
    r"(?P<neg>not\s+)?(?P<where>in|within|outside)\s+the\s+"
    + _qty(1) + _SEP + _qty(2) + r"\s+range\b", re.IGNORECASE)
_SPAN_RE = re.compile(
    r"(?:range|interval)\s+(?:of\s+|from\s+)?" + _qty(1) + _SEP +
    _qty(2) + r"[^.]{0,40}?\b(?:span|width)\s+(?:of|is)\s+"
    r"(?P<approx>" + _APPROX + r"\s+)?" + _qty(3), re.IGNORECASE)
_SPAN_FIRST_RE = re.compile(
    r"\b(?:span|width)\s+of\s+(?P<approx>" + _APPROX + r"\s+)?" +
    _qty(3) + r"[^.]{0,30}?\b(?:range|interval)\s+(?:of\s+|from\s+)?"
    + _qty(1) + _SEP + _qty(2), re.IGNORECASE)
_MIDPOINT_RE = re.compile(
    r"\bmidpoint\s+of\s+(?:the\s+(?:range|interval)\s+(?:of\s+|from\s+)?)?"
    + _qty(1) + _SEP + _qty(2) +
    r"\s+(?:is|was|equals?)\s+(?P<approx>" + _APPROX + r"\s+)?" +
    _qty(3), re.IGNORECASE)
_RANGE_RE = re.compile(
    r"(?:\b(?:range|interval)\s+(?:of\s+|from\s+)?|\bbetween\s+|"
    r"\bwithin\s+)" + _qty(1) + _SEP + _qty(2), re.IGNORECASE)
_NOT_RANGE_PREFIX = re.compile(
    r"\b(?:difference|gap|ratio|choose|choice|either|split|divide|"
    r"distinguish)\b[^.]{0,25}$", re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _raw(match, n):
    value = float(match.group(f"v{n}").replace(",", ""))
    unit = "%" if match.group(f"pct{n}") else (
        (match.group(f"u{n}") or "").lower() or None)
    noun = (match.group(f"noun{n}") or "").lower() or None
    if noun in _STOP_NOUNS:
        noun = None
    return value, unit, noun


def _bounds(match):
    """(lo, hi, unit, noun, reversed) with bounds in stated order
    converted to one unit, or None to skip; ValueError if the two
    bounds measure different things."""
    v1, u1, n1 = _raw(match, 1)
    v2, u2, n2 = _raw(match, 2)
    if u1 and not u2 and not n2:
        u2 = u1
    elif u2 and not u1 and not n1:
        u1 = u2
    if bool(u1) != bool(u2):
        return None
    if u1 and u2:
        if u1 == "%" or u2 == "%":
            if u1 != u2:
                raise ValueError(
                    f"{u1} and {u2} cannot bound one range")
            return v1, v2, "%", None
        converted = _expected(v1, u1, u2)
        if converted is None:
            raise ValueError(
                f"{u1} measures {_UNITS[u1][0]} and {u2} measures "
                f"{_UNITS[u2][0]}; they cannot bound one range")
        return converted, v2, u2, None
    if n1 and n2 and n1.rstrip("s") != n2.rstrip("s"):
        return None  # different bare nouns: not one quantity
    return v1, v2, None, (n1 or n2)


def _value_in(match, n, bound_unit, bound_noun):
    """Quantity n expressed in the bounds' unit, or None to skip;
    ValueError for incompatible units."""
    value, unit, noun = _raw(match, n)
    if bound_unit:
        if not unit:
            return None  # bare value, unit bounds: ambiguous
        if unit == "%" or bound_unit == "%":
            if unit != bound_unit:
                raise ValueError(
                    f"{unit} cannot sit in a {bound_unit} range")
            return value, "%"
        converted = _expected(value, unit, bound_unit)
        if converted is None:
            raise ValueError(
                f"{unit} measures {_UNITS[unit][0]} and the range "
                f"is in {bound_unit} ({_UNITS[bound_unit][0]}); "
                f"it cannot sit in that range")
        return converted, unit
    if unit:
        return None  # unit value, bare bounds: ambiguous
    if noun and bound_noun and noun.rstrip("s") != bound_noun.rstrip("s"):
        return None
    return value, noun or bound_noun


def _label(value, unit_or_noun):
    return f"{value:g} {unit_or_noun}".strip() if unit_or_noun \
        else f"{value:g}"


def extract_ranges(content: str) -> list[dict]:
    """Stated ranges in one output, each checked."""
    results = []
    seen_spans = []

    def add(match, check, claim_span_on_skip=False):
        if any(match.start() < end and start < match.end()
               for start, end in seen_spans):
            return
        try:
            bounds = _bounds(match)
            outcome = check(match, bounds) if bounds else None
        except ValueError as exc:
            seen_spans.append(match.span())
            results.append({"kind": "incompatible_units",
                            "claim": _preview(match.group(0)),
                            "detail": str(exc)})
            return
        if outcome is None:
            if claim_span_on_skip:
                # A skipped membership claim must not be recounted
                # as a standalone (correct) range.
                seen_spans.append(match.span())
            return
        seen_spans.append(match.span())
        results.append(outcome)

    def membership(match, bounds):
        lo_s, hi_s, unit, noun = bounds
        lo, hi = min(lo_s, hi_s), max(lo_s, hi_s)
        got = _value_in(match, 0, unit, noun)
        if got is None:
            return None
        value, value_label_unit = got
        claim = _preview(match.group(0))
        tol = 0.005 * max(abs(lo), abs(hi), 1e-9)
        strict = bool(match.groupdict().get("strict"))
        if strict:
            inside = lo + tol < value < hi - tol
        else:
            inside = lo - tol <= value <= hi + tol
        claimed_inside = not (
            match.groupdict().get("outside")
            or match.groupdict().get("where") == "outside")
        if match.groupdict().get("neg"):
            claimed_inside = not claimed_inside
        if inside == claimed_inside:
            return {"kind": None, "claim": claim}
        where = "inside" if inside else "outside"
        return {"kind": "wrong_membership", "claim": claim,
                "detail": (
                    f"{_label(value, unit or value_label_unit)} is "
                    f"{where} {_label(lo, unit or noun)} to "
                    f"{_label(hi, unit or noun)}")}

    for match in _MEMBERSHIP_RE.finditer(content):
        add(match, membership, claim_span_on_skip=True)
    for match in _IN_RANGE_RE.finditer(content):
        add(match, membership, claim_span_on_skip=True)

    def derived(kind, compute, word):
        def check(match, bounds):
            lo_s, hi_s, unit, noun = bounds
            got = _value_in(match, 3, unit, noun)
            if got is None:
                return None
            claimed, claimed_unit = got
            expected = compute(min(lo_s, hi_s), max(lo_s, hi_s))
            claim = _preview(match.group(0))
            tolerance = max(0.01 * abs(expected), 1e-9)
            if match.groupdict().get("approx"):
                tolerance = max(tolerance, 0.05 * abs(expected))
            if abs(claimed - expected) <= tolerance:
                return {"kind": None, "claim": claim}
            return {"kind": kind, "claim": claim,
                    "detail": (
                        f"the {word} of {_label(lo_s, unit or noun)} "
                        f"to {_label(hi_s, unit or noun)} is "
                        f"{_label(round(expected, 4), unit or noun)}, "
                        f"not {_label(claimed, unit or claimed_unit)}")}
        return check

    for match in _SPAN_RE.finditer(content):
        add(match, derived("wrong_span", lambda lo, hi: hi - lo, "span"))
    for match in _SPAN_FIRST_RE.finditer(content):
        add(match, derived("wrong_span", lambda lo, hi: hi - lo, "span"))
    for match in _MIDPOINT_RE.finditer(content):
        add(match, derived("wrong_midpoint",
                           lambda lo, hi: (lo + hi) / 2, "midpoint"))

    def standalone(match, bounds):
        if _NOT_RANGE_PREFIX.search(content[:match.start()]):
            return None
        lo_s, hi_s, unit, noun = bounds
        claim = _preview(match.group(0))
        if lo_s > hi_s:
            return {"kind": "reversed_range", "claim": claim,
                    "detail": (
                        f"bounds stated high-to-low: "
                        f"{_label(lo_s, unit or noun)} down to "
                        f"{_label(hi_s, unit or noun)}; a range runs "
                        f"low to high")}
        return {"kind": None, "claim": claim}

    for match in _RANGE_RE.finditer(content):
        add(match, standalone)
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step range issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        ranges = extract_ranges(step.content)
        results.append({
            "step": step,
            "ranges_checked": len(ranges),
            "issues": [r for r in ranges if r["kind"]]})
    return results


def ranges(traces, *, agent_name: str | None = None,
           tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated ranges."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_ranges = 0
    ranges_checked = 0
    by_kind = {kind: 0 for kind in RANGE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "ranges_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["ranges_checked"]:
                steps_with_ranges += 1
                ranges_checked += result["ranges_checked"]
                agent["ranges_checked"] += result["ranges_checked"]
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
                "ranges_checked": result["ranges_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with a wrong range is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["ranges_checked"]
        by_agent.append({**agent, "range_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["range_error_rate"] is None,
                                 -(a["range_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif ranges_checked == 0:
        verdict = "no_ranges"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_ranges": steps_with_ranges,
        "ranges_checked": ranges_checked,
        "ranges_correct": ranges_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "range_error_rate": (
            round(total_errors / ranges_checked, 3)
            if ranges_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated ranges in output steps (\"15 seats is between 20 "
            "and 30 seats\", \"a range of 30 to 20\", \"20 to 30, a "
            "span of 15\") are recomputed, converting units with "
            "exact factors. The judge checks that numbers appear in "
            "evidence, never where they sit in an interval, so a "
            "wrong range passes judging whenever the numbers are "
            "grounded -- judge_passed=true on a worst step is "
            "exactly that case. Between/within is inclusive; "
            "\"strictly between\" excludes the ends; a bare \"from "
            "30 to 20\" is a decrease, not a reversed range. "
            "Correct ranges are counted, so the rate is null -- "
            "not zero -- when none was stated. A bare value next "
            "to unit bounds is ambiguous and skipped; spelled-out "
            "numbers and date/time ranges are not parsed."),
    }
