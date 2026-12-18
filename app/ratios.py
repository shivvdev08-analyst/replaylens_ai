"""Ratio audit: grounded numbers, wrong ratio.

The judge checks whether an answer's numbers appear in the evidence.
It never divides them. So "the ratio of 30 boys to 10 girls is 2:1"
passes judging whenever 2 and 1 are grounded somewhere -- even though
30:10 is 3:1. The proportion audit recomputes part/whole shares and
fractions; it deliberately does not parse ratios ("3:1"), whose two
terms are compared with each other, not with a total.

This audit extracts stated ratio claims from output steps and
recomputes them:

- ``wrong_ratio`` -- "the ratio of 30 to 10 is 2:1", "30 boys and
  10 girls is a ratio of 2:1", "30:10 simplifies to 2:1": the claimed
  ratio is not equivalent to the stated quantities (equivalence is
  exact cross-multiplication, so "30 to 10 is 6:2" is clean -- it is
  the same ratio, just not reduced).
- ``not_simplest`` -- "30:10 simplifies to 6:2": equivalent, but a
  "simplifies to" claim promises the reduced form.
- ``wrong_ratio_part`` -- "splitting 50 in the ratio 3:2 gives 25
  and 25": the parts are not the stated total split in that ratio
  (30 and 20). Rounding to the decimals shown is honoured.
- ``impossible_ratio`` -- a zero second term ("30 to 0 is 3:1", a
  claimed "3:0"): no such ratio exists.

Correct claims are counted too, so the error rate has a denominator:
an agent that never states a ratio has none checked, not a perfect
score (``ratio_error_rate`` is null then).

Honest scope: only explicit two-term forms stating both quantities
(or the total and both parts) and the claimed ratio are recomputed;
a bare "a 3:1 ratio" states no quantities and is not counted.
Three-term ratios ("3:2:1"), odds, times ("12:30") and spelled-out
numbers are not parsed.
"""
from __future__ import annotations

import re
from fractions import Fraction

from .models import StepType

_PREVIEW_CHARS = 160
RATIO_KINDS = ("wrong_ratio", "not_simplest", "wrong_ratio_part",
               "impossible_ratio")

_NUM = r"\d[\d,]*(?:\.\d+)?"
# Optional bare noun after a quantity ("30 boys"), never a grammar
# word that would swallow the claim itself.
_NOUN = (r"(?:\s+(?!(?:is|was|are|were|to|and|in|of|the|a|ratio)\b)"
         r"[a-z][a-z-]{1,20})?")
def _ratio(suffix: str = "") -> str:
    return (rf"(?P<c{suffix}>{_NUM})\s*:\s*"
            rf"(?P<d{suffix}>{_NUM})")


_RATIO = _ratio()

# "the ratio of 30 boys to 10 girls is 2:1" /
# "the ratio between 30 and 10 is 2:1"
_RATIO_OF_RE = re.compile(
    rf"(?:the\s+)?ratio\s+(?:of|between)\s+(?P<a>{_NUM}){_NOUN}\s+"
    rf"(?:to|and)\s+(?P<b>{_NUM}){_NOUN}\s+"
    rf"(?:is|was|=)\s+(?:a\s+ratio\s+of\s+)?{_RATIO}",
    re.IGNORECASE)
# "30 boys and 10 girls is a ratio of 2:1" / "30 to 10 is a 2:1 ratio"
_COUNTS_RE = re.compile(
    rf"(?P<a>{_NUM}){_NOUN}\s+(?:and|to)\s+(?P<b>{_NUM}){_NOUN}\s+"
    rf"(?:is|was|are|were|gives?|makes?)\s+"
    rf"(?:a\s+ratio\s+of\s+{_RATIO}|a\s+{_ratio("2")}\s+ratio)",
    re.IGNORECASE)
# "30:10 simplifies to 2:1" / "the ratio 30:10 in simplest form is 2:1"
_SIMPLIFIES_RE = re.compile(
    rf"(?:the\s+ratio\s+)?(?P<a>{_NUM})\s*:\s*(?P<b>{_NUM})\s+"
    rf"(?:simplifies|reduces)\s+to\s+{_RATIO}"
    rf"|(?:the\s+ratio\s+)?(?P<a2>{_NUM})\s*:\s*(?P<b2>{_NUM})\s+"
    rf"in\s+(?:its\s+)?simplest\s+form\s+(?:is|was|=)\s+{_ratio("2")}",
    re.IGNORECASE)
# "splitting 50 in the ratio 3:2 gives 25 and 25" /
# "a 3:2 split of 50 gives 25 and 25"
_PART_RE = re.compile(
    rf"(?:splitting|split|sharing|dividing)\s+(?P<t>{_NUM}){_NOUN}\s+"
    rf"in\s+(?:the\s+)?ratio\s+{_RATIO}\s+"
    rf"(?:gives?|yields?|is|was)\s+(?P<p>{_NUM}){_NOUN}\s+and\s+"
    rf"(?P<q>{_NUM})"
    rf"|a\s+{_ratio("2")}\s+split\s+of\s+(?P<t2>{_NUM}){_NOUN}\s+"
    rf"(?:gives?|yields?|is|was)\s+(?P<p2>{_NUM}){_NOUN}\s+and\s+"
    rf"(?P<q2>{_NUM})",
    re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _frac(raw: str) -> Fraction:
    return Fraction(raw.replace(",", ""))


def _fmt(value: Fraction) -> str:
    if value.denominator == 1:
        return f"{value.numerator:,}"
    text = f"{float(value):,.4f}".rstrip("0").rstrip(".")
    return text if text not in ("-0", "") else "0"


def _reduced(a: Fraction, b: Fraction) -> str:
    """A:B in simplest integer form, e.g. 30:10 -> "3:1"."""
    ratio = a / b
    return f"{ratio.numerator}:{ratio.denominator}"


def _check_ratio(claim: str, a: Fraction, b: Fraction,
                 c: Fraction, d: Fraction,
                 simplest: bool) -> dict:
    if b == 0 or d == 0:
        return {"kind": "impossible_ratio", "claim": claim,
                "detail": ("a ratio with a zero second term does "
                           "not exist")}
    if a * d != b * c:
        return {"kind": "wrong_ratio", "claim": claim,
                "detail": (f"{_fmt(a)}:{_fmt(b)} is "
                           f"{_reduced(a, b)}, not "
                           f"{_fmt(c)}:{_fmt(d)}")}
    if simplest:
        # Equivalent, but "simplifies to" promises the reduced form.
        reduced = a / b
        if (c, d) != (reduced.numerator, reduced.denominator):
            return {"kind": "not_simplest", "claim": claim,
                    "detail": (f"{_fmt(c)}:{_fmt(d)} is the same "
                               f"ratio but not simplest form; "
                               f"{_fmt(a)}:{_fmt(b)} simplifies to "
                               f"{_reduced(a, b)}")}
    return {"kind": None, "claim": claim}


def _check_part(claim: str, total: Fraction, c: Fraction,
                d: Fraction, p_raw: str, q_raw: str) -> dict:
    if c + d == 0 or d == 0:
        return {"kind": "impossible_ratio", "claim": claim,
                "detail": ("a ratio with a zero second term does "
                           "not exist")}
    p, q = _frac(p_raw), _frac(q_raw)
    expected_p = total * c / (c + d)
    expected_q = total * d / (c + d)

    def _close(claimed: Fraction, raw: str,
               expected: Fraction) -> bool:
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tolerance = Fraction(1, 2 * 10 ** decimals)
        return abs(claimed - expected) <= tolerance

    if _close(p, p_raw, expected_p) and _close(q, q_raw, expected_q):
        return {"kind": None, "claim": claim}
    return {"kind": "wrong_ratio_part", "claim": claim,
            "detail": (f"splitting {_fmt(total)} in the ratio "
                       f"{_fmt(c)}:{_fmt(d)} gives "
                       f"{_fmt(expected_p)} and {_fmt(expected_q)}, "
                       f"not {_fmt(p)} and {_fmt(q)}")}


def extract_ratios(content: str) -> list[dict]:
    """Stated ratio claims in one output, each checked."""
    found = []
    for regex in (_RATIO_OF_RE, _COUNTS_RE, _SIMPLIFIES_RE, _PART_RE):
        for match in regex.finditer(content):
            found.append((regex, match))
    found.sort(key=lambda pair: pair[1].start())

    results = []
    covered_until = -1
    for regex, match in found:
        if match.start() < covered_until:
            continue  # same claim seen by two patterns
        covered_until = match.end()
        claim = _preview(match.group(0))
        groups = match.groupdict()
        if regex is _PART_RE:
            total = _frac(groups["t"] or groups["t2"])
            results.append(_check_part(
                claim, total,
                _frac(groups["c"] or groups["c2"]),
                _frac(groups["d"] or groups["d2"]),
                groups["p"] or groups["p2"],
                groups["q"] or groups["q2"]))
            continue
        a = _frac(groups["a"] or groups.get("a2"))
        b = _frac(groups["b"] or groups.get("b2"))
        results.append(_check_ratio(
            claim, a, b,
            _frac(groups["c"] or groups.get("c2")),
            _frac(groups["d"] or groups.get("d2")),
            simplest=regex is _SIMPLIFIES_RE))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step ratio issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_ratios(step.content)
        results.append({
            "step": step,
            "ratios_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def ratios(traces, *, agent_name: str | None = None,
           tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated ratios."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_ratios = 0
    ratios_checked = 0
    by_kind = {kind: 0 for kind in RATIO_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "ratios_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["ratios_checked"]:
                steps_with_ratios += 1
                ratios_checked += result["ratios_checked"]
                agent["ratios_checked"] += result["ratios_checked"]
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
                "ratios_checked": result["ratios_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"]
                                 for i in result["issues"]}),
                # Passed judging with a wrong ratio is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["ratios_checked"]
        by_agent.append({**agent, "ratio_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["ratio_error_rate"] is None,
                                 -(a["ratio_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif ratios_checked == 0:
        verdict = "no_ratios"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_ratios": steps_with_ratios,
        "ratios_checked": ratios_checked,
        "ratios_correct": ratios_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "ratio_error_rate": (
            round(total_errors / ratios_checked, 3)
            if ratios_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated ratios in output steps (\"the ratio of 30 boys "
            "to 10 girls is 2:1\", \"30:10 simplifies to 2:1\", "
            "\"splitting 50 in the ratio 3:2 gives 25 and 25\") are "
            "recomputed exactly. The judge checks that numbers "
            "appear in evidence, never divides them, so a wrong "
            "ratio passes judging whenever its terms are grounded "
            "-- judge_passed=true on a worst step is exactly that "
            "case. An equivalent but unreduced ratio (\"30 to 10 "
            "is 6:2\") is clean unless the answer claims it "
            "\"simplifies to\" that form (not_simplest). Only "
            "explicit two-term forms stating both quantities are "
            "checked; a bare \"a 3:1 ratio\", three-term ratios, "
            "odds and times are not counted. Correct claims are "
            "counted, so the rate is null -- not zero -- when none "
            "was stated. Spelled-out numbers are not parsed."),
    }
