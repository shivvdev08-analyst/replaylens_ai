"""Combinatorics audit: grounded numbers, wrong counting maths.

The judge checks whether an answer's numbers appear in the
evidence. It never counts arrangements. So "5 factorial is
100" passes judging whenever 5 and 100 are grounded
somewhere -- even though 5! is 120 -- and "10 choose 3 is
720" passes the same way, even though 720 is 10P3 (order
matters) and 10C3 is 120. The powers/logarithms audits
recompute those claims but do not parse counting language;
this audit closes that gap.

This audit extracts stated counting claims from output
steps and recomputes them exactly (integer arithmetic):

- ``wrong_factorial`` -- "5 factorial is 100", "5! = 100",
  "the factorial of 5 is 100", including the classic trap
  0! = 1 ("0 factorial is 0" is wrong: there is exactly one
  way to arrange nothing).
- ``wrong_combination`` -- "10 choose 3 is 720", "10C3 =
  720", "C(10, 3) is 720", "the number of ways to choose 3
  from 10 is 720", including nC0 = nCn = 1 and nC1 = n.
  Choosing more than is available gives 0 ways, so "5
  choose 7 is 0" is correct and any positive claim is wrong.
- ``wrong_permutation`` -- "10P3 is 120", "P(10, 3) = 120",
  "permutations of 10 taken 3 at a time is 120", "the
  number of ways to arrange 3 out of 10 is 120". Order
  matters, so this is the combination count times 3!.
- ``impossible_count`` -- a factorial, combination or
  permutation of a negative count, or choosing/arranging a
  negative number of items, claimed as a real value.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable
counting claim has none checked, not a perfect score
(``combinatorics_error_rate`` is null then). An explicitly
approximate claim ("about 3,600,000" for 10!) gets a 5%
tolerance; otherwise the comparison is exact.

Honest scope: only explicit forms stating the counts and
the claimed value in one sentence are recomputed -- a bare
"the answer is 120" is not counted. Counts above 100 are
not parsed (the exact value runs to hundreds of digits and
no answer states it in full), spelled-out numbers are not
parsed, and a non-integer factorial ("2.5!") is not parsed
either -- the gamma function gives it a value, so flagging
it as impossible would be wrong. Repeated-item arrangements
("MISSISSIPPI" style) and stars-and-bars are not parsed.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
_MAX_N = 100
COMBINATORICS_KINDS = (
    "wrong_factorial", "wrong_combination",
    "wrong_permutation", "impossible_count")

_INT = r"-?\d[\d,]*"
_CLAIMED = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)?\s*"
_EQ = r"(?:=|is|equals?|gives?)\s*"

# "5 factorial is 120", "0 factorial = 1"
_FACTORIAL_WORD_RE = re.compile(
    rf"(?<![\w.])(?P<n>{_INT})\s+factorial\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_CLAIMED})", re.IGNORECASE)
# "the factorial of 5 is 120"
_FACTORIAL_OF_RE = re.compile(
    rf"\bfactorial\s+of\s+(?P<n>{_INT})\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_CLAIMED})", re.IGNORECASE)
# "5! is 120", "5! = 120" (integer only: "2.5!" is gamma, skipped)
_FACTORIAL_BANG_RE = re.compile(
    rf"(?<![\w.])(?P<n>{_INT})!\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_CLAIMED})", re.IGNORECASE)
# "10 choose 3 is 120"
_CHOOSE_RE = re.compile(
    rf"(?<![\w.])(?P<n>{_INT})\s+choose\s+(?P<r>{_INT})\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_CLAIMED})", re.IGNORECASE)
# "10C3 is 120", "10P3 = 720" (also 10 C 3 with spaces)
_NCR_RE = re.compile(
    rf"(?<![\w.])(?P<n>{_INT})\s*(?P<kind>[CP])\s*(?P<r>{_INT})\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_CLAIMED})")
# "C(10, 3) is 120", "P(10, 3) = 720"
_CNR_RE = re.compile(
    rf"\b(?P<kind>[CP])\s*\(\s*(?P<n>{_INT})\s*,\s*"
    rf"(?P<r>{_INT})\s*\)\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_CLAIMED})")
# "combinations of 10 taken 3 at a time is 120",
# "permutations of 10 taken 3 at a time = 720"
_TAKEN_RE = re.compile(
    rf"\b(?P<kind>combinations?|permutations?)\s+of\s+"
    rf"(?P<n>{_INT})(?:\s+items?)?\s+taken\s+(?P<r>{_INT})"
    rf"(?:\s+at\s+a\s+time)?\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_CLAIMED})", re.IGNORECASE)
# "the number of ways to choose/select 3 from/out of 10 is 120",
# "ways to arrange 3 out of 10 is 720" (arrange = order matters)
_WAYS_RE = re.compile(
    rf"\bways?\s+to\s+(?P<verb>choose|select|pick|arrange|order)"
    rf"\s+(?P<r>{_INT})(?:\s+items?)?\s+(?:from|out\s+of)\s+"
    rf"(?P<n>{_INT})\s*{_EQ}"
    rf"{_APPROX}(?P<claimed>{_CLAIMED})", re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e18:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _int(raw: str) -> int:
    return int(raw.replace(",", ""))


def _verdict(claim: str, kind: str, raw: str,
             expected: int, label: str) -> dict:
    claimed = float(raw.replace(",", ""))
    tolerance = 0.0
    if re.search(r"\b(about|around|roughly|approximately)\b",
                 claim, re.IGNORECASE):
        tolerance = abs(expected) * 0.05
    if abs(claimed - expected) <= tolerance:
        return {"kind": None, "claim": claim}
    return {"kind": kind, "claim": claim,
            "detail": (f"{label} is {_fmt(expected)}, "
                       f"not {_fmt(claimed)}")}


def _impossible(claim: str, detail: str) -> dict:
    return {"kind": "impossible_count", "claim": claim,
            "detail": detail}


def _factorial_claim(claim: str, n: int, raw: str) -> dict | None:
    if n < 0:
        return _impossible(
            claim, f"{n} factorial is undefined: factorials "
                   f"count arrangements of a non-negative "
                   f"number of items (0! = 1)")
    if n > _MAX_N:
        return None
    return _verdict(claim, "wrong_factorial", raw,
                    math.factorial(n), f"{n} factorial")


def _choose_claim(claim: str, n: int, r: int, raw: str,
                  permutation: bool) -> dict | None:
    label = f"{n}{'P' if permutation else 'C'}{r}"
    if n < 0 or r < 0:
        return _impossible(
            claim, f"{label} is undefined: you cannot "
                   f"{'arrange' if permutation else 'choose'} "
                   f"from a negative number of items")
    if n > _MAX_N:
        return None
    # Choosing/arranging more than is available: 0 ways.
    if r > n:
        expected = 0
    elif permutation:
        expected = math.perm(n, r)
    else:
        expected = math.comb(n, r)
    kind = ("wrong_permutation" if permutation
            else "wrong_combination")
    return _verdict(claim, kind, raw, expected, label)


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    found: list[tuple[int, int, dict]] = []

    def add(match, result):
        if result is not None:
            found.append((match.start(), match.end(), result))

    for regex in (_FACTORIAL_WORD_RE, _FACTORIAL_OF_RE,
                  _FACTORIAL_BANG_RE):
        for match in regex.finditer(sentence):
            add(match, _factorial_claim(
                claim, _int(match.group("n")),
                match.group("claimed")))
    for match in _CHOOSE_RE.finditer(sentence):
        add(match, _choose_claim(
            claim, _int(match.group("n")),
            _int(match.group("r")), match.group("claimed"),
            permutation=False))
    for regex in (_NCR_RE, _CNR_RE):
        for match in regex.finditer(sentence):
            add(match, _choose_claim(
                claim, _int(match.group("n")),
                _int(match.group("r")), match.group("claimed"),
                permutation=match.group("kind") == "P"))
    for match in _TAKEN_RE.finditer(sentence):
        add(match, _choose_claim(
            claim, _int(match.group("n")),
            _int(match.group("r")), match.group("claimed"),
            permutation=match.group("kind").lower().startswith("p")))
    for match in _WAYS_RE.finditer(sentence):
        add(match, _choose_claim(
            claim, _int(match.group("n")),
            _int(match.group("r")), match.group("claimed"),
            permutation=match.group("verb").lower()
            in ("arrange", "order")))

    found.sort(key=lambda item: item[0])
    results, covered_until = [], -1
    for start, end, result in found:
        if start < covered_until:
            continue  # overlapping form already counted
        covered_until = end
        results.append(result)
    return results


def extract_combinatorics(content: str) -> list[dict]:
    """Stated counting claims in one output, each checked."""
    results = []
    # Do not split after "5!" -- that bang is factorial, not a
    # sentence end; split after "!" only when a letter precedes it.
    for sentence in re.split(r"(?<=[.?])\s+|(?<=[A-Za-z])!\s+",
                             content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step combinatorics issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_combinatorics(step.content)
        results.append({
            "step": step,
            "combinatorics_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def combinatorics(traces, *, agent_name: str | None = None,
                  tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated counting claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in COMBINATORICS_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "combinatorics_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["combinatorics_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "combinatorics_claims_checked"]
                agent["combinatorics_claims_checked"] += result[
                    "combinatorics_claims_checked"]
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
                "combinatorics_claims_checked": result[
                    "combinatorics_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong counts is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["combinatorics_claims_checked"]
        by_agent.append({**agent, "combinatorics_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["combinatorics_error_rate"] is None,
        -(a["combinatorics_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_combinatorics_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_combinatorics_claims": steps_with_claims,
        "combinatorics_claims_checked": claims_checked,
        "combinatorics_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "combinatorics_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated counting claims in output steps are "
            "recomputed exactly: 5 factorial is 120, not 100, "
            "10 choose 3 is 120 (720 is 10P3, where order "
            "matters), and 0! is 1. The judge checks that "
            "numbers appear in evidence, never counts "
            "arrangements, so wrong counting maths passes "
            "judging whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Only explicit forms stating the counts and "
            "the claimed value are checked; a bare \"the "
            "answer is 120\" is not counted. Choosing more "
            "than is available gives 0 ways; a negative count "
            "is impossible. Correct claims are counted, so "
            "the rate is null -- not zero -- when none was "
            "stated. Counts above 100, spelled-out numbers "
            "and non-integer factorials are not parsed."),
    }
