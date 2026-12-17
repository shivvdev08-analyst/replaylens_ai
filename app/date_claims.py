"""Date-claims audit: dates that are grounded but calendrically wrong.

The judge checks whether the numbers and words in an answer appear in
the evidence. It never consults a calendar. So "Thursday, 18 December
2026 is the drive date" passes judging when the evidence says the
drive is 18 December 2026 -- even though that date is a Friday. The
same blind spot covers a deadline of "31 February 2026" (a day that
does not exist) and "30 days after 1 January 2026 is 15 February
2026" (it is 31 January): every number can be grounded while the
date itself is wrong, and a wrong weekday or deadline is exactly the
kind of error a reader acts on.

This audit recomputes the date claims an output step actually states:

- ``weekday_mismatch`` -- a weekday named next to a full date that
  falls on a different weekday ("Thursday, 18 December 2026",
  "18 December 2026 (Thursday)", "December 18, 2026, a Thursday").
- ``invalid_date`` -- a stated date that does not exist: 31 February,
  29 February in a non-leap year, 2026-02-30.
- ``wrong_date_offset`` -- "30 days after 1 January 2026 is
  15 February 2026", "2 weeks before 31 January 2026 is ...".
- ``wrong_duration`` -- "from 1 January 2026 to 31 January 2026 is
  45 days" (30 elapsed days; 31 counting both endpoints is also
  accepted, since both conventions are in real use).

Correct claims are counted too, so the error rate has a denominator:
an agent that never states a checkable date has no claims, not a
perfect score (``claim_error_rate`` is null then). A bare valid date
with no weekday, offset or duration attached is not a claim -- there
is nothing to recompute, and whether it is the *right* date is the
judge's grounding question, not this audit's.

Honest scope: only full dates with a year are checked ("18 December"
alone cannot be weekday- or leap-checked), in day-month-year,
month-day-year and ISO forms. Ambiguous numeric forms (12/18/2026
vs 18/12/2026) are deliberately not parsed -- guessing the locale
would manufacture errors. Month/year offsets ("1 month after
31 January") are not checked: month-end conventions differ. The
calendar is proleptic Gregorian, which is what ``datetime`` computes.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta

from .models import StepType

_PREVIEW_CHARS = 160
DATE_CLAIM_KINDS = (
    "weekday_mismatch", "invalid_date",
    "wrong_date_offset", "wrong_duration",
)

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3,
    "march": 3, "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
    "september": 9, "oct": 10, "october": 10, "nov": 11,
    "november": 11, "dec": 12, "december": 12,
}
_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2, "thursday": 3, "thu": 3, "thur": 3,
    "thurs": 3, "friday": 4, "fri": 4, "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}
_MONTH = r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|" \
         r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|" \
         r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(\d{4})"
# One full date: ISO, "18 December 2026", or "December 18, 2026".
# Groups: 1-3 ISO y/m/d, 4-6 d/Mon/y, 7-9 Mon/d/y.
_DATE = (
    r"(?:(\d{4})-(\d{1,2})-(\d{1,2})"
    r"|" + _DAY + r"\s+" + _MONTH + r"\.?\s*,?\s*" + _YEAR +
    r"|" + _MONTH + r"\.?\s+" + _DAY + r"\s*,?\s*" + _YEAR + r")"
)
_DATE_RE = re.compile(r"\b" + _DATE + r"\b", re.IGNORECASE)
_WEEKDAY = r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|" \
           r"Sunday|Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)"
# Weekday immediately before the date ("Thursday, 18 December 2026")
# or immediately after it ("18 December 2026 (Thursday)",
# "December 18, 2026, a Thursday"). "Immediately" is what makes it a
# claim about that date rather than a nearby unrelated weekday.
_WEEKDAY_BEFORE_RE = re.compile(
    r"\b" + _WEEKDAY + r"\.?\s*,?\s+" + _DATE + r"\b", re.IGNORECASE)
_WEEKDAY_AFTER_RE = re.compile(
    r"\b" + _DATE + r"\s*(?:\(\s*|,\s*(?:a\s+)?|\s+-\s+)" + _WEEKDAY +
    r"\.?\s*\)?\b", re.IGNORECASE)
_OFFSET_RE = re.compile(
    r"\b(\d{1,4})\s+(days?|weeks?)\s+(after|before|from)\s+" + _DATE +
    r"\s*(?:is|=|equals|falls on|gives|would be)\s+" + _DATE + r"\b",
    re.IGNORECASE)
_DURATION_FROM_RE = re.compile(
    r"\bfrom\s+" + _DATE + r"\s+to\s+" + _DATE +
    r"\s*(?:is|=|equals|spans?|lasts?)?\s*(\d{1,4})\s+(days?|weeks?)\b",
    re.IGNORECASE)
_DURATION_BETWEEN_RE = re.compile(
    r"\b(\d{1,4})\s+(days?|weeks?)\s+between\s+" + _DATE +
    r"\s+and\s+" + _DATE + r"\b", re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _PREVIEW_CHARS:
        return text[:_PREVIEW_CHARS - 1] + "…"
    return text


def _parse_date(groups: tuple, offset: int) -> tuple[date | None, str]:
    """Parse the 9 date groups starting at ``offset`` in a match.

    Returns (date, "") for a real date, (None, reason) for a stated
    date that does not exist. Groups are ISO y/m/d, then d/Mon/y,
    then Mon/d/y -- exactly one triple is populated.
    """
    iso = groups[offset:offset + 3]
    dmy = groups[offset + 3:offset + 6]
    mdy = groups[offset + 6:offset + 9]
    if iso[0] is not None:
        year, month, day = (int(iso[0]), int(iso[1]), int(iso[2]))
    elif dmy[0] is not None:
        day = int(dmy[0])
        month = _MONTHS[dmy[1].lower()]
        year = int(dmy[2])
    else:
        month = _MONTHS[mdy[0].lower()]
        day = int(mdy[1])
        year = int(mdy[2])
    if not 1 <= month <= 12:
        return None, f"month {month} does not exist"
    days_in_month = calendar.monthrange(year, month)[1]
    if not 1 <= day <= days_in_month:
        month_name = calendar.month_name[month]
        return None, (f"{month_name} {year} has {days_in_month} days, "
                      f"so day {day} does not exist")
    return date(year, month, day), ""


def _fmt(day: date) -> str:
    return day.strftime("%d %B %Y").lstrip("0")


def scan_output(text: str) -> tuple[int, list[dict]]:
    """Return (date claims checked, wrong claims) for one output."""
    claims = 0
    wrong: list[dict] = []

    def add(kind: str, matched: str, claimed: str, expected: str,
            detail: str) -> None:
        wrong.append({
            "kind": kind, "matched": _preview(matched),
            "claimed": claimed, "expected": expected, "detail": detail,
        })

    # Invalid dates: every stated full date is existence-checked.
    # A valid bare date is not counted as a claim (nothing stated
    # about it to recompute); an invalid one is itself the error.
    for match in _DATE_RE.finditer(text):
        parsed, reason = _parse_date(match.groups(), 0)
        if parsed is None:
            claims += 1
            add("invalid_date", match.group(0), match.group(0),
                "a date that exists", reason)

    # Weekday claims, before or after the date. An invalid date is
    # already counted above; its weekday cannot also be checked.
    for regex, weekday_group, date_offset in (
            (_WEEKDAY_BEFORE_RE, 1, 1), (_WEEKDAY_AFTER_RE, 10, 0)):
        for match in regex.finditer(text):
            parsed, _ = _parse_date(match.groups(), date_offset)
            if parsed is None:
                continue
            claims += 1
            claimed_name = match.group(weekday_group)
            actual = calendar.day_name[parsed.weekday()]
            if _WEEKDAYS[claimed_name.lower()] != parsed.weekday():
                add("weekday_mismatch", match.group(0),
                    claimed_name.capitalize(), actual,
                    f"{_fmt(parsed)} is a {actual}, "
                    f"not a {claimed_name.capitalize()}")

    # Offsets: "N days/weeks after|before|from DATE is DATE".
    for match in _OFFSET_RE.finditer(text):
        groups = match.groups()
        amount = int(groups[0])
        unit_days = 7 if groups[1].lower().startswith("week") else 1
        direction = groups[2].lower()
        start, _ = _parse_date(groups, 3)
        claimed_date, _ = _parse_date(groups, 12)
        if start is None or claimed_date is None:
            continue  # invalid date already counted on its own
        claims += 1
        delta = timedelta(days=amount * unit_days)
        expected = start - delta if direction == "before" \
            else start + delta
        if claimed_date != expected:
            add("wrong_date_offset", match.group(0),
                _fmt(claimed_date), _fmt(expected),
                f"{amount} {groups[1].lower()} {direction} "
                f"{_fmt(start)} is {_fmt(expected)}")

    # Durations, both phrasings. Elapsed days and the inclusive
    # count (both endpoints) are both accepted for day claims;
    # week claims may round to the nearest week.
    duration_matches = []
    for match in _DURATION_FROM_RE.finditer(text):
        groups = match.groups()
        duration_matches.append(
            (match, _parse_date(groups, 0)[0],
             _parse_date(groups, 9)[0],
             int(groups[18]), groups[19]))
    for match in _DURATION_BETWEEN_RE.finditer(text):
        groups = match.groups()
        duration_matches.append(
            (match, _parse_date(groups, 2)[0],
             _parse_date(groups, 11)[0],
             int(groups[0]), groups[1]))
    for match, start, end, amount, unit in duration_matches:
        if start is None or end is None:
            continue
        claims += 1
        elapsed = abs((end - start).days)
        if unit.lower().startswith("week"):
            ok = abs(amount * 7 - elapsed) <= 3
            expected = f"{elapsed} days (about {round(elapsed / 7)} weeks)"
        else:
            ok = amount in (elapsed, elapsed + 1)
            expected = f"{elapsed} days"
        if not ok:
            add("wrong_duration", match.group(0),
                f"{amount} {unit.lower()}", expected,
                f"{_fmt(start)} to {_fmt(end)} is {elapsed} elapsed "
                f"days")

    return claims, wrong


def date_claims(traces, *, agent_name: str | None = None,
                tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for stated dates that are calendrically wrong."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in DATE_CLAIM_KINDS}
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
                # Passed judging with a wrong date is the point.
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
        verdict = "no_date_claims"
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
            "Stated date claims in output steps are recomputed "
            "against the calendar: weekday named next to a full "
            "date, dates that do not exist (31 February, 29 "
            "February in a non-leap year), day/week offsets from a "
            "date, and durations between two dates. The judge "
            "checks numbers against evidence but never consults a "
            "calendar, so a wrong weekday passes judging whenever "
            "the date itself is grounded -- judge_passed=true on a "
            "worst step is exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero -- when no "
            "checkable date claim was stated; a bare valid date is "
            "not a claim. Only full dates with a year are checked; "
            "ambiguous numeric forms (12/18/2026) and month/year "
            "offsets are not parsed."),
    }
