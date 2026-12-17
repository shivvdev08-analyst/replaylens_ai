"""Arithmetic audit: numbers that are grounded but computed wrong.

The judge checks whether the numbers in an answer appear in the
evidence. It never recomputes them. So "30 seats and 12 extra seats,
so 30 + 12 = 45 seats" passes judging whenever 45 happens to appear
somewhere in the evidence (a 45-day trial, say), and when it does not,
the flag only says "45 not supported" -- not that the answer is 42.
A wrong total, a wrong percentage, a growth rate computed off the
wrong base: these are the errors a reader trusts most, because the
working is shown.

This audit recomputes the arithmetic an output step actually states:

- ``wrong_expression`` -- ``30 + 12 = 45``, ``3 x 4 equals 13``,
  chains with normal precedence (``2 + 3 * 4 = 20`` is wrong: 14).
- ``wrong_percent_of`` -- "20% of 500 is 120" (100), "120 is 20% of
  500" (500 x 20% is 100).
- ``wrong_percent_change`` -- "grew from 100 to 150, a 40% increase"
  (50%); also a stated increase where the value fell, or vice versa.
- ``wrong_parts_total`` -- "30, 40 and 20 add up to 100" (90).
- ``wrong_percent_shares`` -- shares/split/breakdown percentages that
  do not sum to 100 ("40%, 35% and 30%" is 105%).
- ``division_by_zero`` -- an expression dividing by zero stated as
  equal to a number.

Correct claims are counted too, so the error rate has a denominator:
an agent that never shows working has no claims, not a perfect score
(``claim_error_rate`` is null then). Rounding is honoured -- a claim
is only wrong when it is further from the recomputed value than
rounding to the decimals shown allows (``1 / 3 = 0.33`` is fine), and
an explicitly approximate claim ("about 43") gets a 5% tolerance.

Honest scope: only stated arithmetic in these shapes is checked.
Word-form maths ("thirty plus twelve"), unstated derivations, and a
correct computation from wrong inputs are all invisible here -- the
judge's grounding check and this audit cover different halves.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
ARITHMETIC_KINDS = (
    "wrong_expression", "wrong_percent_of", "wrong_percent_change",
    "wrong_parts_total", "wrong_percent_shares", "division_by_zero",
)

_NUM = r"(?:[₹$€£]\s*)?(\d[\d,]*(?:\.\d+)?)"
_OP = r"(\+|-|×|\*|x|/|÷)"
_EXPR_RE = re.compile(
    _NUM + r"((?:\s*" + _OP + r"\s*" + _NUM + r")+)"
    r"\s*(?:=|equals|is)\s*(?:about\s+|approx\.?\s+|around\s+|~\s*)?"
    + _NUM + r"\s*(%?)",
    re.IGNORECASE)
# Operand/operator pairs inside the captured tail of an expression.
_TAIL_RE = re.compile(_OP + r"\s*" + _NUM, re.IGNORECASE)
_PERCENT_OF_RE = re.compile(
    _NUM + r"\s*%\s+of\s+" + _NUM +
    r"\s*(?:=|equals|is)\s*(?:about\s+|approx\.?\s+|around\s+|~\s*)?"
    + _NUM, re.IGNORECASE)
_IS_PERCENT_OF_RE = re.compile(
    _NUM + r"\s+is\s+" + _NUM + r"\s*%\s+of\s+" + _NUM, re.IGNORECASE)
_PERCENT_CHANGE_RE = re.compile(
    r"\b(increas\w*|rose|rise\w*|grew|grow\w*|jump\w*|decreas\w*|"
    r"fell|fall\w*|drop\w*|declin\w*|shrank|shrink\w*)\b"
    r"[^.!?\n]{0,40}?\bfrom\s+" + _NUM + r"\s+to\s+" + _NUM +
    r"[^.!?\n]{0,40}?" + _NUM + r"\s*%",
    re.IGNORECASE)
_FROM_TO_PERCENT_RE = re.compile(
    r"\bfrom\s+" + _NUM + r"\s+to\s+" + _NUM +
    r"[^.!?\n]{0,30}?\b" + _NUM +
    r"\s*%\s+(increase|decrease|rise|fall|growth|decline|drop)\b",
    re.IGNORECASE)
_PARTS_TOTAL_RE = re.compile(
    _NUM + r"((?:\s*,\s*" + _NUM + r")+(?:\s*,?\s+and\s+" + _NUM +
    r")?|\s+and\s+" + _NUM + r")"
    r"\s+(?:add\s+up\s+to|adds\s+up\s+to|total|totals|sum\s+to|"
    r"make|makes)\s+(?:about\s+|around\s+|~\s*)?" + _NUM,
    re.IGNORECASE)
_SHARES_RE = re.compile(
    r"\b(?:shares?|split|breakdown|allocation|mix)\b[^.!?\n]{0,60}?"
    r"((?:" + _NUM + r"\s*%\s*(?:,|and)\s*){1,}" + _NUM + r"\s*%)",
    re.IGNORECASE)
_APPROX_RE = re.compile(
    r"\b(?:about|approx\w*|around|roughly|nearly|almost|~)\b",
    re.IGNORECASE)
_UP_WORDS = ("increas", "rose", "rise", "grew", "grow", "jump")


def _preview(text: str) -> str:
    text = " ".join((text or "").split())
    return text[:_PREVIEW_CHARS].rstrip() + "…" \
        if len(text) > _PREVIEW_CHARS else text


def _value(raw: str) -> float:
    return float(raw.replace(",", ""))


def _fmt(value: float) -> str:
    text = f"{value:,.4f}".rstrip("0").rstrip(".")
    return text if text not in ("-0", "") else "0"


def _is_wrong(claimed_raw: str, expected: float, sentence: str) -> bool:
    claimed = _value(claimed_raw)
    decimals = len(claimed_raw.split(".")[1]) if "." in claimed_raw else 0
    tolerance = 0.5 * 10 ** -decimals + 1e-9
    if _APPROX_RE.search(sentence):
        tolerance = max(tolerance, abs(expected) * 0.05)
    return abs(claimed - expected) > tolerance


def _evaluate(first: float, tail: str) -> float | None:
    """Evaluate number (op number)+ with * / before + -. None = /0."""
    values = [first]
    ops: list[str] = []
    for op, raw in _TAIL_RE.findall(tail):
        ops.append(op.lower())
        values.append(_value(raw))
    # First pass: multiplication/division collapse left to right.
    collapsed = [values[0]]
    pending: list[str] = []
    for op, value in zip(ops, values[1:]):
        if op in ("*", "×", "x"):
            collapsed[-1] *= value
        elif op in ("/", "÷"):
            if value == 0:
                return None
            collapsed[-1] /= value
        else:
            pending.append(op)
            collapsed.append(value)
    result = collapsed[0]
    for op, value in zip(pending, collapsed[1:]):
        result = result + value if op == "+" else result - value
    return result


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(".", 0, start), text.rfind("\n", 0, start)) + 1
    right = text.find(".", end)
    return text[left:right if right != -1 else len(text)]


def scan_output(text: str) -> tuple[int, list[dict]]:
    """(arithmetic claims stated, wrong ones) in one output text."""
    text = text or ""
    claims = 0
    wrong: list[dict] = []
    claimed_spans: list[tuple[int, int]] = []

    def overlaps(start: int, end: int) -> bool:
        return any(start < e and s < end for s, e in claimed_spans)

    def record(kind: str, match: re.Match, claimed_raw: str,
               expected: float, detail: str) -> None:
        nonlocal claims
        if overlaps(match.start(), match.end()):
            return
        claimed_spans.append((match.start(), match.end()))
        claims += 1
        sentence = _sentence_around(text, match.start(), match.end())
        if _is_wrong(claimed_raw, expected, sentence):
            wrong.append({
                "kind": kind,
                "matched": _preview(match.group(0)),
                "claimed": _fmt(_value(claimed_raw)),
                "expected": _fmt(expected),
                "detail": detail,
            })

    for match in _EXPR_RE.finditer(text):
        # "2026-12-17 = ..." style dates and "3 x" letter cases are
        # already excluded by requiring a stated result; a bare
        # "x" operator needs spaces so "3x4" identifiers stay out.
        expected = _evaluate(_value(match.group(1)), match.group(2))
        if expected is None:
            if overlaps(match.start(), match.end()):
                continue
            claimed_spans.append((match.start(), match.end()))
            claims += 1
            wrong.append({
                "kind": "division_by_zero",
                "matched": _preview(match.group(0)),
                "claimed": _fmt(_value(match.group(5))),
                "expected": "undefined",
                "detail": "divides by zero but states a numeric result",
            })
            continue
        if match.group(6) == "%":
            expected *= 100
        record("wrong_expression", match, match.group(5), expected,
               f"recomputes to {_fmt(expected)}"
               + ("%" if match.group(6) == "%" else ""))

    for match in _PERCENT_OF_RE.finditer(text):
        expected = _value(match.group(1)) / 100 * _value(match.group(2))
        record("wrong_percent_of", match, match.group(3), expected,
               f"{_fmt(_value(match.group(1)))}% of "
               f"{_fmt(_value(match.group(2)))} is {_fmt(expected)}")

    for match in _IS_PERCENT_OF_RE.finditer(text):
        expected = _value(match.group(2)) / 100 * _value(match.group(3))
        record("wrong_percent_of", match, match.group(1), expected,
               f"{_fmt(_value(match.group(2)))}% of "
               f"{_fmt(_value(match.group(3)))} is {_fmt(expected)}")

    for pattern, groups in ((_PERCENT_CHANGE_RE, (1, 2, 3, 4)),
                            (_FROM_TO_PERCENT_RE, (4, 1, 2, 3))):
        for match in pattern.finditer(text):
            word = match.group(groups[0]).lower()
            start_v = _value(match.group(groups[1]))
            end_v = _value(match.group(groups[2]))
            if start_v == 0:
                continue
            expected = abs(end_v - start_v) / abs(start_v) * 100
            direction_ok = (end_v >= start_v) == word.startswith(
                _UP_WORDS)
            if overlaps(match.start(), match.end()):
                continue
            claimed_spans.append((match.start(), match.end()))
            claims += 1
            sentence = _sentence_around(
                text, match.start(), match.end())
            if not direction_ok or _is_wrong(
                    match.group(groups[3]), expected, sentence):
                wrong.append({
                    "kind": "wrong_percent_change",
                    "matched": _preview(match.group(0)),
                    "claimed": _fmt(_value(match.group(groups[3]))) + "%",
                    "expected": _fmt(expected) + "%",
                    "detail": (
                        f"from {_fmt(start_v)} to {_fmt(end_v)} is a "
                        f"{_fmt(expected)}% "
                        f"{'increase' if end_v >= start_v else 'decrease'}"),
                })

    for match in _PARTS_TOTAL_RE.finditer(text):
        parts = [_value(match.group(1))]
        parts += [_value(raw) for raw in
                  re.findall(r"\d[\d,]*(?:\.\d+)?", match.group(2))]
        # The tail capture also holds its own numbers only; the
        # claimed total is the final group.
        claimed_raw = match.group(match.lastindex)
        if len(parts) < 3:
            continue
        record("wrong_parts_total", match, claimed_raw, sum(parts),
               "parts add up to " + _fmt(sum(parts)))

    for match in _SHARES_RE.finditer(text):
        shares = [_value(raw) for raw in
                  re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*%", match.group(1))]
        if len(shares) < 2 or overlaps(match.start(), match.end()):
            continue
        claimed_spans.append((match.start(), match.end()))
        claims += 1
        total = sum(shares)
        # Each share may itself be rounded: allow half a point each.
        if abs(total - 100) > 0.5 * len(shares) + 1e-9:
            wrong.append({
                "kind": "wrong_percent_shares",
                "matched": _preview(match.group(0)),
                "claimed": _fmt(total) + "%",
                "expected": "100%",
                "detail": "shares sum to " + _fmt(total) + "%, not 100%",
            })

    return claims, wrong


def arithmetic(traces, *, agent_name: str | None = None,
               tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for stated arithmetic that does not compute."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in ARITHMETIC_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "claims_checked": 0, "errors": 0,
        })
        for step in trace.steps:
            if step.type != StepType.output:
                continue
            steps_checked += 1
            agent["steps_checked"] += 1
            claims, found = scan_output(step.content)
            if claims:
                steps_with_claims += 1
                claims_checked += claims
                agent["claims_checked"] += claims
            if not found:
                continue
            agent["steps_with_errors"] += 1
            agent["errors"] += len(found)
            traces_affected.add(trace.id)
            for item in found:
                by_kind[item["kind"]] += 1
            worst.append({
                "trace_id": trace.id, "step_id": step.id,
                "agent_name": trace.agent_name,
                "input_preview": _preview(trace.input),
                "output_preview": _preview(step.content),
                "evidence_chunks": len(step.evidence_chunks),
                "claims_checked": claims,
                "error_count": len(found),
                "kinds": sorted({f["kind"] for f in found}),
                # Passed judging with wrong maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": found,
            })

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["claims_checked"]
        by_agent.append({**agent, "claim_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["claim_error_rate"] is None,
                                 -(a["claim_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_arithmetic_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_claims": steps_with_claims,
        "claims_checked": claims_checked,
        "claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "claim_error_rate": (round(total_errors / claims_checked, 3)
                             if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated arithmetic in output steps is recomputed: "
            "expressions (normal precedence), percent-of, percent "
            "change, parts totals, and share splits summing to 100. "
            "The judge checks numbers against evidence but never "
            "recomputes them, so a wrong total passes judging "
            "whenever the wrong result appears somewhere in the "
            "evidence -- judge_passed=true on a worst step is exactly "
            "that case. Rounding to the decimals shown is honoured "
            "and approximate claims get 5% tolerance. Correct claims "
            "are counted, so the rate is null -- not zero -- when no "
            "arithmetic was stated. Word-form maths and correct "
            "computation from wrong inputs are not checked."),
    }
