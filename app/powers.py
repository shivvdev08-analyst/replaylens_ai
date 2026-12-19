"""Powers & roots audit: grounded numbers, wrong exponent maths.

The judge checks whether an answer's numbers appear in the
evidence. It never raises a number to a power. So "2 to the
power of 10 is 512" passes judging whenever 2, 10 and 512 are
grounded somewhere -- even though 2^10 is 1024 (512 is 2^9) --
and "the square root of 144 is 13" passes the same way. No
other audit parses exponent language: arithmetic recomputes
+ - * / expressions, geometry squares sides for area; neither
checks a stated power or root.

This audit extracts stated power/root claims from output steps
and recomputes them:

- ``wrong_power`` -- "2^10 = 512", "2 to the power of 10 is
  512", "12 squared is 124", "the cube of 5 is 100", including
  zero and negative exponents ("5^0 is 0" -- it is 1; "2^-2 is
  -4" -- it is 0.25).
- ``wrong_root`` -- "the square root of 144 is 13", "cube root
  of 27 is 9", "4th root of 81 is 9", "√144 = 13". The
  principal root is meant, so a negative square root is wrong
  even though it squares back.
- ``impossible_power`` -- 0 to a negative power, 0^0, a
  fractional power of a negative base, or an even root of a
  negative number claimed as a real value.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable power or
root claim has none checked, not a perfect score
(``power_error_rate`` is null then). Rounding to the decimals
shown is honoured ("square root of 2 is 1.41") and an
explicitly approximate claim ("about 1.4") gets a 5% tolerance.

Honest scope: only explicit forms stating base, exponent/root
and claimed value in one sentence are recomputed -- a bare
"the answer is 1024" is not counted. Scientific notation
("3 x 10^4 = 30,000") is deliberately skipped rather than
misread as 10^4, huge exponents that overflow a float are not
parsed, and spelled-out numbers, logarithms and complex roots
are not parsed.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
POWER_KINDS = ("wrong_power", "wrong_root", "impossible_power")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)?\s*"
_EQ = r"(?:=|is|equals?|gives?)\s*"

_POWER_CARET_RE = re.compile(
    rf"(?P<base>{_NUM})\s*(?:\^|\*\*)\s*(?P<exp>{_NUM})\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_NUM})", re.IGNORECASE)
_POWER_WORDS_RE = re.compile(
    rf"(?P<base>{_NUM})\s+(?:raised\s+)?to\s+the\s+power\s+"
    rf"(?:of\s+)?(?P<exp>{_NUM})\s*{_EQ}{_APPROX}"
    rf"(?P<claimed>{_NUM})", re.IGNORECASE)
_SQUARED_RE = re.compile(
    rf"(?P<base>{_NUM})\s+(?P<which>squared|cubed)\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_NUM})", re.IGNORECASE)
_SQUARE_OF_RE = re.compile(
    rf"(?:the\s+)?(?P<which>square|cube)\s+of\s+(?P<base>{_NUM})"
    rf"\s*{_EQ}{_APPROX}(?P<claimed>{_NUM})", re.IGNORECASE)
_ROOT_WORDS_RE = re.compile(
    rf"(?:the\s+)?(?P<which>square|cube|(?P<n>\d+)(?:st|nd|rd|th))"
    rf"\s+root\s+of\s+(?P<rad>{_NUM})\s*{_EQ}{_APPROX}"
    rf"(?P<claimed>{_NUM})", re.IGNORECASE)
_ROOT_SYMBOL_RE = re.compile(
    rf"(?P<sym>√|∛)\s*(?P<rad>{_NUM})\s*{_EQ}{_APPROX}"
    rf"(?P<claimed>{_NUM})", re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _value(raw: str) -> float:
    return float(raw.replace(",", ""))


def _verdict(claim: str, kind: str, claimed: float, raw: str,
             expected: float, label: str) -> dict:
    decimals = len(raw.lstrip("-").split(".")[1]) if "." in raw else 0
    tolerance = 0.5 * (10 ** -decimals)
    if re.search(r"\b(about|around|roughly|approximately)\b",
                 claim, re.IGNORECASE):
        tolerance = max(tolerance, abs(expected) * 0.05)
    tolerance = max(tolerance, abs(expected) * 1e-9)
    if abs(claimed - expected) <= tolerance + 1e-12:
        return {"kind": None, "claim": claim}
    return {"kind": kind, "claim": claim,
            "detail": (f"{label} is {_fmt(expected)}, "
                       f"not {_fmt(claimed)}")}


def _impossible(claim: str, detail: str) -> dict:
    return {"kind": "impossible_power", "claim": claim,
            "detail": detail}


def _power_claim(claim: str, base: float, exp: float,
                 raw: str) -> dict | None:
    claimed = _value(raw)
    label = f"{_fmt(base)} to the power of {_fmt(exp)}"
    if base == 0 and exp == 0:
        return _impossible(claim, "0 to the power of 0 is "
                                  "undefined, not a value")
    if base == 0 and exp < 0:
        return _impossible(
            claim, "0 to a negative power would divide by zero")
    if base < 0 and exp != int(exp):
        return _impossible(
            claim, "a fractional power of a negative base is "
                   "not a real number")
    if abs(exp) > 1000:
        return None  # overflow territory; not parsed
    try:
        expected = base ** exp
    except OverflowError:
        return None
    if isinstance(expected, complex) or not math.isfinite(expected):
        return None
    return _verdict(claim, "wrong_power", claimed, raw,
                    expected, label)


def _root_claim(claim: str, degree: int, radicand: float,
                raw: str, name: str) -> dict | None:
    claimed = _value(raw)
    if degree <= 0:
        return None
    if radicand < 0 and degree % 2 == 0:
        return _impossible(
            claim, f"the {name} of a negative number is not a "
                   f"real number")
    expected = (abs(radicand) ** (1.0 / degree))
    if radicand < 0:
        expected = -expected
    # Snap near-integers: 144 ** 0.5 is 12.000000000000002-ish
    # territory on some platforms; the claim is about 12.
    if abs(expected - round(expected)) < 1e-9:
        expected = float(round(expected))
    return _verdict(claim, "wrong_root", claimed, raw, expected,
                    f"the {name} of {_fmt(radicand)}")


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    found: list[tuple[int, int, dict]] = []

    def add(match, result):
        if result is not None:
            found.append((match.start(), match.end(), result))

    for match in _POWER_CARET_RE.finditer(sentence):
        # Scientific notation "3 x 10^4 = 30,000": the claimed
        # value belongs to the product, not to 10^4 alone.
        before = sentence[:match.start()].rstrip()
        if re.search(r"(?:\d\s*(?:x|×|\*))$", before,
                     re.IGNORECASE):
            continue
        add(match, _power_claim(claim, _value(match.group("base")),
                                _value(match.group("exp")),
                                match.group("claimed")))
    for match in _POWER_WORDS_RE.finditer(sentence):
        add(match, _power_claim(claim, _value(match.group("base")),
                                _value(match.group("exp")),
                                match.group("claimed")))
    for regex in (_SQUARED_RE, _SQUARE_OF_RE):
        for match in regex.finditer(sentence):
            exp = 2.0 if match.group("which").startswith("square") \
                else 3.0
            add(match, _power_claim(
                claim, _value(match.group("base")), exp,
                match.group("claimed")))
    for match in _ROOT_WORDS_RE.finditer(sentence):
        which = match.group("which").lower()
        if which == "square":
            degree, name = 2, "square root"
        elif which == "cube":
            degree, name = 3, "cube root"
        else:
            degree = int(match.group("n"))
            name = f"{degree}th root"
        add(match, _root_claim(claim, degree,
                               _value(match.group("rad")),
                               match.group("claimed"), name))
    for match in _ROOT_SYMBOL_RE.finditer(sentence):
        degree = 2 if match.group("sym") == "√" else 3
        name = "square root" if degree == 2 else "cube root"
        add(match, _root_claim(claim, degree,
                               _value(match.group("rad")),
                               match.group("claimed"), name))

    found.sort(key=lambda item: item[0])
    results, covered_until = [], -1
    for start, end, result in found:
        if start < covered_until:
            continue  # overlapping form already counted
        covered_until = end
        results.append(result)
    return results


def extract_powers(content: str) -> list[dict]:
    """Stated power/root claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.!?])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step power/root issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_powers(step.content)
        results.append({
            "step": step,
            "power_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def powers(traces, *, agent_name: str | None = None,
           tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated power/root claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in POWER_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "power_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["power_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["power_claims_checked"]
                agent["power_claims_checked"] += result[
                    "power_claims_checked"]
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
                "power_claims_checked": result[
                    "power_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong powers is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["power_claims_checked"]
        by_agent.append({**agent, "power_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["power_error_rate"] is None,
        -(a["power_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_power_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_power_claims": steps_with_claims,
        "power_claims_checked": claims_checked,
        "power_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "power_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated power and root claims in output steps are "
            "recomputed: 2 to the power of 10 is 1,024, not 512 "
            "(that is 2^9), 5^0 is 1, 2^-2 is 0.25, and the "
            "square root of 144 is 12, not 13. The judge checks "
            "that numbers appear in evidence, never raises a "
            "number to a power, so wrong exponent maths passes "
            "judging whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Only explicit forms stating base, exponent "
            "or root and claimed value are checked; a bare "
            "\"the answer is 1024\" is not counted, and "
            "scientific notation is skipped rather than "
            "misread. 0 to a negative power, 0^0 and an even "
            "root of a negative number are impossible. Correct "
            "claims are counted, so the rate is null -- not "
            "zero -- when none was stated. Logarithms, complex "
            "roots and spelled-out numbers are not parsed."),
    }
