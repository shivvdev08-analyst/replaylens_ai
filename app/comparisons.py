"""Comparison audit: grounded numbers, wrong comparison.

The judge checks whether an answer's numbers appear in the evidence.
It never compares them. So "the session lasts 2 hours, which is
shorter than 90 minutes" passes judging whenever both numbers are
grounded -- even though 2 hours is longer. The same shape covers
"30 days is longer than 720 hours" (they are equal), "60 seats is
twice 25 seats" (it is 2.4x), and "50 is 50% more than 40" (25%).

This audit extracts stated comparisons from output steps and
recomputes them, converting units with the same exact factors as
the unit-conversion audit:

- ``wrong_comparison`` -- "X is more/less/longer/heavier/... than
  Y" (also ``>``/``<``/``>=``/``<=`` and "exceeds") where the
  recomputed order disagrees; claiming strictly more/less for
  equal quantities counts as wrong.
- ``wrong_ratio`` -- "X is twice/double/triple/half/N times/N% more
  or less than Y" where the recomputed ratio disagrees beyond
  rounding tolerance (about/roughly widens it).
- ``incompatible_units`` -- the two sides measure different things
  ("5 kg is more than 10 km"), so no comparison exists.

Correct comparisons are counted too, so the error rate has a
denominator: an agent that never compares has no comparisons
checked, not a perfect score (``comparison_error_rate`` is null
then).

Honest scope: both sides must be explicit numbers, with units on
both sides or neither (a bare side next to a unit side is
ambiguous and skipped); bare sides with different nouns ("60 seats
vs 25 tables") are skipped. Superlatives ("the largest"), rankings
without both numbers, ranges and spelled-out numbers are not
parsed. A comparison stated without an explicit comparator word or
symbol is not extracted.
"""
from __future__ import annotations

import re

from .models import StepType
from .unit_conversions import _UNITS, _UNIT_ALT, _expected

_PREVIEW_CHARS = 160
COMPARISON_KINDS = ("wrong_comparison", "wrong_ratio",
                    "incompatible_units")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|approximately|approx\.?|roughly|around|nearly|almost|~|≈)"
# One side: number, optional unit, optional bare noun ("60 seats").
def _qty(n):
    return (rf"(?P<v{n}>{_NUM})\s*(?:(?P<u{n}>{_UNIT_ALT})(?![a-z/])"
            rf"|(?P<noun{n}>[a-z][a-z-]{{1,20}}))?")
_GREATER = (r"(?:more|greater|higher|larger|bigger|longer|heavier|"
            r"faster|older|taller|wider|deeper|hotter|warmer|"
            r"stronger|further|farther)")
_LESS = (r"(?:less|fewer|smaller|shorter|lighter|slower|younger|"
         r"lower|narrower|shallower|colder|cooler|weaker|closer)")
_STOP_NOUNS = {"is", "was", "are", "were", "than", "the", "a", "an",
               "and", "or", "of", "to", "in", "on", "at", "by"}

_COMPARE_RE = re.compile(
    _qty(1) +
    rf"(?:,?\s+(?:which|that)\s+|\s+)(?:(?:is|was|are|were)\s+)?(?P<neg>not\s+|n't\s+)?"
    rf"(?:(?P<gt>{_GREATER})|(?P<lt>{_LESS}))\s+than\s+" +
    _qty(2), re.IGNORECASE)
_SYMBOL_RE = re.compile(
    _qty(1) + r"\s*(?P<op>>=|<=|>|<)\s*" + _qty(2),
    re.IGNORECASE)
_EXCEEDS_RE = re.compile(
    _qty(1) +
    r"\s+(?:exceeds|exceeded|surpasses|surpassed|outweighs|"
    r"outweighs)\s+" + _qty(2), re.IGNORECASE)
_RATIO_WORDS = {"twice": 2.0, "double": 2.0, "triple": 3.0,
                "quadruple": 4.0, "half": 0.5, "quarter": 0.25}
_RATIO_RE = re.compile(
    _qty(1) +
    rf"\s+(?:is|was|are|were)\s+(?P<approx>{_APPROX}\s+)?"
    r"(?:(?P<word>twice|double|triple|quadruple|half|quarter)"
    r"|(?P<times>\d[\d,]*(?:\.\d+)?)\s*(?:times|x\b|×)"
    r"|(?P<pct>\d[\d,]*(?:\.\d+)?)\s*%\s*(?P<pctdir>more|less|"
    r"greater|higher|lower|fewer))"
    r"(?:\s+as\s+(?:much|many|long|heavy|large|big|fast|tall|"
    r"wide|old)\s+as|\s+than|\s+of)?\s+" +
    _qty(2), re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _sides(match) -> tuple[float, float, str, str] | None:
    """(v1 in v2's units, v2, label1, label2), or a skip/incompatible
    marker: returns None to skip, raises ValueError for incompatible."""
    v1 = float(match.group("v1").replace(",", ""))
    v2 = float(match.group("v2").replace(",", ""))
    u1 = (match.group("u1") or "").lower() or None
    u2 = (match.group("u2") or "").lower() or None
    n1 = (match.group("noun1") or "").lower() or None
    n2 = (match.group("noun2") or "").lower() or None
    if n1 in _STOP_NOUNS:
        n1 = None
    if n2 in _STOP_NOUNS:
        n2 = None
    if bool(u1) != bool(u2):
        return None  # one bare side next to a unit side: ambiguous
    if u1 and u2:
        converted = _expected(v1, u1, u2)
        if converted is None:
            raise ValueError(
                f"{u1} measures {_UNITS[u1][0]} and {u2} measures "
                f"{_UNITS[u2][0]}; they cannot be compared")
        return converted, v2, f"{v1:g} {u1}", f"{v2:g} {u2}"
    if n1 and n2 and n1.rstrip("s") != n2.rstrip("s"):
        return None  # different bare nouns: not one quantity
    label = n1 or n2 or ""
    return v1, v2, f"{v1:g} {label}".strip(), f"{v2:g} {label}".strip()


def _compound_prefix(content: str, start: int) -> bool:
    # "5 ft 10 in is longer than ..." -- tail of a compound measure.
    return bool(re.search(rf"{_NUM}\s*(?:{_UNIT_ALT})\s*$",
                          content[:start], re.IGNORECASE))


def extract_comparisons(content: str) -> list[dict]:
    """Stated comparisons in one output, each checked."""
    results = []
    seen_spans = []

    def add(match, check):
        if any(match.start() < end and start < match.end()
               for start, end in seen_spans):
            return
        if _compound_prefix(content, match.start()):
            return
        try:
            sides = _sides(match)
        except ValueError as exc:
            seen_spans.append(match.span())
            results.append({"kind": "incompatible_units",
                            "claim": _preview(match.group(0)),
                            "detail": str(exc)})
            return
        if sides is None:
            return
        seen_spans.append(match.span())
        results.append(check(match, sides))

    def order_check(direction, strict=True):
        def check(match, sides):
            a, b, label1, label2 = sides
            claim = _preview(match.group(0))
            tol = 0.005 * max(abs(a), abs(b), 1e-9)
            if direction == "gt":
                ok = a > b + tol if strict else a >= b - tol
                word = "more than" if strict else "at least"
            else:
                ok = a < b - tol if strict else a <= b + tol
                word = "less than" if strict else "at most"
            if ok:
                return {"kind": None, "claim": claim}
            relation = ("equal to" if abs(a - b) <= tol else
                        "more than" if a > b else "less than")
            return {"kind": "wrong_comparison", "claim": claim,
                    "detail": (f"{label1} is {relation} {label2}, "
                               f"not {word} it")}
        return check

    for match in _COMPARE_RE.finditer(content):
        direction = "gt" if match.group("gt") else "lt"
        if match.group("neg"):
            # "not more than" = at most; "not less than" = at least.
            flipped = "lt" if direction == "gt" else "gt"
            add(match, order_check(flipped, strict=False))
        else:
            add(match, order_check(direction))
    for match in _SYMBOL_RE.finditer(content):
        op = match.group("op")
        add(match, order_check("gt" if ">" in op else "lt",
                               strict="=" not in op))
    for match in _EXCEEDS_RE.finditer(content):
        add(match, order_check("gt"))

    def ratio_check(match, sides):
        a, b, label1, label2 = sides
        claim = _preview(match.group(0))
        if match.group("word"):
            claimed_ratio = _RATIO_WORDS[match.group("word").lower()]
        elif match.group("times"):
            claimed_ratio = float(
                match.group("times").replace(",", ""))
        else:
            pct = float(match.group("pct").replace(",", ""))
            sign = 1 if match.group("pctdir").lower() in (
                "more", "greater", "higher") else -1
            claimed_ratio = 1 + sign * pct / 100
        if b == 0:
            return {"kind": "wrong_ratio", "claim": claim,
                    "detail": (f"{label2} is zero, so no ratio "
                               f"against it exists")}
        actual = a / b
        tolerance = 0.02 * abs(claimed_ratio)
        if match.group("approx"):
            tolerance = max(tolerance, 0.05 * abs(claimed_ratio))
        if abs(actual - claimed_ratio) <= tolerance:
            return {"kind": None, "claim": claim}
        return {"kind": "wrong_ratio", "claim": claim,
                "detail": (f"{label1} is {actual:.4g}x {label2}, "
                           f"not {claimed_ratio:.4g}x")}

    for match in _RATIO_RE.finditer(content):
        add(match, ratio_check)
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step comparison issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        comparisons = extract_comparisons(step.content)
        results.append({
            "step": step,
            "comparisons_checked": len(comparisons),
            "issues": [c for c in comparisons if c["kind"]]})
    return results


def comparisons(traces, *, agent_name: str | None = None,
                tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated comparisons."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_comparisons = 0
    comparisons_checked = 0
    by_kind = {kind: 0 for kind in COMPARISON_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "comparisons_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["comparisons_checked"]:
                steps_with_comparisons += 1
                comparisons_checked += result["comparisons_checked"]
                agent["comparisons_checked"] += (
                    result["comparisons_checked"])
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
                "comparisons_checked": result["comparisons_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with a wrong comparison is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["comparisons_checked"]
        by_agent.append({**agent, "comparison_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["comparison_error_rate"] is None,
                                 -(a["comparison_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif comparisons_checked == 0:
        verdict = "no_comparisons"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_comparisons": steps_with_comparisons,
        "comparisons_checked": comparisons_checked,
        "comparisons_correct": comparisons_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "comparison_error_rate": (
            round(total_errors / comparisons_checked, 3)
            if comparisons_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated comparisons in output steps (\"2 hours is "
            "shorter than 90 minutes\", \"60 seats is twice 25 "
            "seats\", \"50 is 50% more than 40\") are recomputed, "
            "converting units with exact factors. The judge checks "
            "that numbers appear in evidence, never how they "
            "compare, so a wrong comparison passes judging whenever "
            "both numbers are grounded -- judge_passed=true on a "
            "worst step is exactly that case. Claiming strictly "
            "more/less for equal quantities is wrong; \"not more "
            "than\" is read as at-most. Correct comparisons are "
            "counted, so the rate is null -- not zero -- when none "
            "was stated. Both sides need explicit numbers with "
            "units on both sides or neither; superlatives, ranges "
            "and spelled-out numbers are not parsed."),
    }
