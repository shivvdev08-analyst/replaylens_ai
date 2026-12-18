"""List-count audit: grounded numbers, wrong number of items.

The judge checks whether the numbers in an answer appear in the
evidence. It never counts the list the answer itself gives. So
"There are 3 tiers: Basic, Standard, Premium and Enterprise" passes
judging whenever 3 and the tier names are grounded -- even though
four tiers are listed. A stated count that disagrees with its own
enumeration is one of the most visible agent errors: the reader
counts along and the answer contradicts itself.

This audit extracts stated counts from output steps and recounts:

- ``wrong_list_count`` -- a stated count (digits or spelled out,
  "three options") whose inline enumeration ("3 tiers: Basic,
  Standard, Premium and Enterprise"), bullet list or numbered list
  actually contains a different number of items.
- ``numbering_error`` -- a numbered list starting at 1 whose numbers
  are not 1, 2, 3, ... (a duplicate or skipped number), whether or
  not a count was stated. A list starting above 1 may be continuing
  an earlier list, so it is not checked.

Correct lists are counted too, so the error rate has a denominator:
an agent that never states a count has none checked, not a perfect
score (``list_count_error_rate`` is null then).

Honest scope: only explicit stated counts attached to an enumeration
in the same sentence or the list immediately following are checked.
Approximate counts ("about 3 options:") and ranges ("3-4 options")
are not counted, nested sub-items are not counted (only the
top-level list), and an inline enumeration whose items contain
commas of their own can be miscounted -- items are split on commas
and a final "and"/"or", so this is a recount heuristic, not parsing.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
LIST_COUNT_KINDS = ("wrong_list_count", "numbering_error")

_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20,
}
_COUNT = (r"(?:\d{1,3}|" + "|".join(_WORD_NUMBERS) + r")")
# A stated count: "3 tiers", "three options", optionally preceded by
# a determiner/quantifier phrase. The noun must look plural (end in
# s) so "3 day trial:" and units of a quantity are not list claims.
_STATED_RE = re.compile(
    r"(?<!\w)(?P<approx>about|approximately|approx\.?|roughly|around|"
    r"nearly|almost|at least|at most|up to|more than|over)?\s*"
    r"(?<![0-9][-–])(?<![0-9][-–] )(?<![0-9] [-–])"
    r"(?P<count>" + _COUNT + r")(?!\s*[-–]\s*\d)"
    r"\s+(?P<noun>[a-z][a-z-]*s)\b",
    re.IGNORECASE)
_BULLET_RE = re.compile(r"^(?P<indent>[ \t]*)[-*•]\s+\S")
_NUMBERED_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<num>\d{1,3})[.)]\s+\S")


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _count_value(raw: str) -> int:
    raw = raw.lower()
    return _WORD_NUMBERS.get(raw, None) or int(raw)


def _stated_in(text: str):
    """(count, noun) stated in text, or None (approx counts skipped)."""
    for match in _STATED_RE.finditer(text):
        if match.group("approx"):
            continue
        return _count_value(match.group("count")), match.group("noun")
    return None


def _inline_items(rest: str) -> list[str] | None:
    """Items in an inline enumeration, or None if it is not one."""
    rest = rest.strip().rstrip(".")
    if not rest or ":" in rest:
        return None
    if ";" in rest:
        items = [part.strip() for part in rest.split(";")]
    else:
        parts = [part.strip() for part in rest.split(",")]
        if len(parts) == 1:
            # "Basic and Standard" with no comma.
            items = re.split(r"\s+(?:and|or)\s+", parts[0])
        else:
            tail = re.split(r"\s+(?:and|or)\s+", parts[-1])
            items = parts[:-1] + tail
    items = [re.sub(r"^(?:and|or)\s+", "", item).strip()
             for item in items]
    items = [item for item in items if item]
    if len(items) < 2:
        return None
    # Long prose fragments are not list items; a comma inside one
    # item would already have split it, so bail out rather than
    # recount a sentence as a list.
    if any(len(item.split()) > 8 for item in items):
        return None
    return items


def extract_list_counts(content: str) -> list[dict]:
    """Stated list counts in one output, each recounted."""
    results: list[dict] = []
    lines = content.splitlines()

    def add(kind, claim, detail=None):
        entry = {"kind": kind, "claim": _preview(claim)}
        if detail:
            entry["detail"] = detail
        results.append(entry)

    def check_count(stated, noun, actual, claim):
        if stated == actual:
            add(None, claim)
        else:
            add("wrong_list_count", claim,
                f"stated {stated} {noun} but listed {actual} "
                f"item{'s' if actual != 1 else ''}")

    i = 0
    while i < len(lines):
        line = lines[i]
        # A block list: consecutive bullet/numbered lines. Blank
        # lines inside the block are tolerated; a non-list line
        # ends it. Only the shallowest indent counts as items, so
        # nested sub-items do not inflate the recount.
        block = []
        j = i
        while j < len(lines):
            bullet = _BULLET_RE.match(lines[j])
            numbered = _NUMBERED_RE.match(lines[j])
            if bullet or numbered:
                match = bullet or numbered
                block.append((len(match.group("indent")),
                              int(numbered.group("num"))
                              if numbered else None, lines[j]))
                j += 1
            elif not lines[j].strip() and block:
                j += 1
            else:
                break
        if block:
            top = min(indent for indent, _, _ in block)
            items = [entry for entry in block if entry[0] == top]
            numbers = [num for _, num, _ in items if num is not None]
            # The stated count, if any, sits in the lines just
            # before the list (usually ending with a colon).
            stated = None
            for back in range(i - 1, max(i - 3, -1), -1):
                if lines[back].strip():
                    stated = _stated_in(lines[back])
                    claim_line = lines[back]
                    break
            if stated:
                check_count(stated[0], stated[1], len(items),
                            claim_line + " " + items[0][2] + " …")
            if len(numbers) >= 2 and numbers[0] == 1:
                expected = list(range(1, len(numbers) + 1))
                claim = " ".join(text.strip()
                                 for _, _, text in items)
                if numbers == expected:
                    if not stated:
                        add(None, claim)
                else:
                    add("numbering_error", claim,
                        "numbered " + ", ".join(map(str, numbers))
                        + " instead of "
                        + ", ".join(map(str, expected)))
            i = j
            continue
        i += 1

    # Inline enumerations, sentence by sentence, skipping lines
    # that are list items themselves (handled above).
    for line in lines:
        if _BULLET_RE.match(line) or _NUMBERED_RE.match(line):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            match = _STATED_RE.search(sentence)
            if not match or match.group("approx"):
                continue
            rest = sentence[match.end():]
            link = re.match(
                r"(?:(?:\s+[a-z][a-z-]*){0,3}?\s*(?::|;|—|–|-)"
                r"|(?:\s+[a-z][a-z-]*){0,2}?\s*"
                r"\b(?:are|is|include[sd]?|including)\b)\s*",
                rest, re.IGNORECASE)
            if not link:
                continue
            # A colon with nothing after it introduces a block
            # list, already recounted above.
            items = _inline_items(rest[link.end():])
            if items is None:
                continue
            check_count(_count_value(match.group("count")),
                        match.group("noun"), len(items), sentence)
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step list-count issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_list_counts(step.content)
        results.append({
            "step": step,
            "list_counts_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def list_counts(traces, *, agent_name: str | None = None,
                tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for stated counts that miscount their list."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_list_counts = 0
    list_counts_checked = 0
    by_kind = {kind: 0 for kind in LIST_COUNT_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "list_counts_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["list_counts_checked"]:
                steps_with_list_counts += 1
                list_counts_checked += result["list_counts_checked"]
                agent["list_counts_checked"] += \
                    result["list_counts_checked"]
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
                "list_counts_checked": result["list_counts_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"]
                                 for i in result["issues"]}),
                # Passed judging with a miscounted list is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["list_counts_checked"]
        by_agent.append({**agent, "list_count_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["list_count_error_rate"] is None,
                                 -(a["list_count_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif list_counts_checked == 0:
        verdict = "no_list_counts"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_list_counts": steps_with_list_counts,
        "list_counts_checked": list_counts_checked,
        "list_counts_correct": list_counts_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "list_count_error_rate": (
            round(total_errors / list_counts_checked, 3)
            if list_counts_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated list counts in output steps (\"3 tiers: Basic, "
            "Standard, Premium and Enterprise\", \"here are three "
            "steps:\" followed by a bullet or numbered list) are "
            "recounted against the enumeration the answer itself "
            "gives. The judge checks that numbers appear in "
            "evidence, never counts the list, so a miscount passes "
            "judging whenever the numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. A numbered list starting at 1 whose numbers "
            "skip or repeat is numbering_error; a list starting "
            "above 1 may continue an earlier list and is not "
            "checked. Approximate counts (\"about 3 options\") and "
            "ranges are not counted, nested sub-items are not "
            "counted, and correct lists are counted too, so the "
            "rate is null -- not zero -- when no count was stated."),
    }
