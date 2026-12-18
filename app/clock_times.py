"""Clock-time audit: grounded times, wrong clock arithmetic.

The judge checks whether an answer's numbers appear in the evidence.
It never does clock arithmetic. So "the workshop from 9:30 am to
11:15 am lasts 2 hours 15 minutes" passes judging whenever 2 and 15
are grounded somewhere -- even though 9:30 to 11:15 is 1 hour 45
minutes. The date-claims audit recomputes calendar dates and the
ratio audit deliberately does not parse times ("12:30"); neither
recomputes what happens between two clock times, which is exactly
the arithmetic a reader acts on (when to show up, when it ends).

This audit extracts stated clock-time claims from output steps and
recomputes them:

- ``wrong_duration`` -- "from 9:30 am to 11:15 am lasts 2 hours
  15 minutes" (1 hour 45 minutes); overnight spans wrap past
  midnight ("from 11:00 pm to 1:00 am lasts 2 hours" is clean).
- ``wrong_end_time`` -- "starts at 9:30 am, lasts 90 minutes, ends
  at 11:15 am" (11:00 am); "90 minutes after 9:30 am is 11:15 am".
- ``wrong_start_time`` -- "90 minutes before 11:15 am is 9:30 am"
  (9:45 am).
- ``wrong_clock_conversion`` -- "14:30 is 3:30 pm" (2:30 pm),
  "2:30 pm is 15:30" (14:30).
- ``invalid_time`` -- a stated time that does not exist: "9:75 am",
  "13:30 pm", "25:30" inside a claim.

Correct claims are counted too, so the error rate has a denominator:
an agent that never states a checkable clock claim has none checked,
not a perfect score (``clock_time_error_rate`` is null then). An
explicitly approximate duration ("about 2 hours") gets a tolerance
of 5 minutes or 5%, whichever is larger.

Honest scope: only explicit forms stating both times (or a time and
a duration) are recomputed; a bare "the meeting is at 9:30" states
nothing checkable and is not counted. Both times must carry am/pm
or neither (24-hour) in a duration claim -- with only one meridiem
the intended half-day is a guess. Seconds, time zones, spelled-out
times ("half past nine") and dates are not parsed; the date-claims
audit covers calendar dates.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
CLOCK_TIME_KINDS = ("wrong_duration", "wrong_end_time",
                    "wrong_start_time", "wrong_clock_conversion",
                    "invalid_time")


def _time(prefix: str) -> str:
    return (rf"(?P<{prefix}h>\d{{1,2}}):(?P<{prefix}m>\d{{2}})"
            rf"(?:\s*(?P<{prefix}mer>a\.m\.|p\.m\.|am|pm))?")


# A stated duration: "1 hour 45 minutes" / "90 minutes" / "1.5 hours".
_DURATION = (
    r"(?:(?P<dh>\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\s*(?:and\s*)?"
    r"(?P<dm>\d+)\s*(?:minutes?|mins?|m)\b"
    r"|(?P<dmin>\d+(?:\.\d+)?)\s*(?:minutes?|mins?)\b"
    r"|(?P<dhr>\d+(?:\.\d+)?)\s*(?:hours?|hrs?)\b)")
_APPROX = r"(?P<approx>about|around|roughly|approximately)?\s*"

# "from 9:30 am to 11:15 am lasts 2 hours 15 minutes"
_DURATION_RE = re.compile(
    rf"(?:from|between)\s+{_time('a')}\s+(?:to|and|until)\s+"
    rf"{_time('b')}\s*,?\s*"
    rf"(?:lasts?|is|was|takes?)\s+{_APPROX}{_DURATION}",
    re.IGNORECASE)
# "starts at 9:30 am, lasts 90 minutes, ends at 11:15 am"
_END_RE = re.compile(
    rf"(?:starts?|begins?|starting|beginning)\s+at\s+{_time('a')}"
    rf"\s*,?\s*(?:and\s+)?(?:lasts?|runs?|takes?|for)\s+"
    rf"{_APPROX}{_DURATION}\s*,?\s*(?:and\s+)?"
    rf"(?:ends?|finishes?)\s+at\s+{_time('b')}",
    re.IGNORECASE)
# "90 minutes after 9:30 am is 11:00 am"
_OFFSET_RE = re.compile(
    rf"{_APPROX}{_DURATION}\s+(?P<dir>after|before)\s+"
    rf"{_time('a')}\s+(?:is|was|=)\s+{_time('b')}",
    re.IGNORECASE)
# "14:30 is 2:30 pm" / "2:30 pm is 14:30" (exactly one meridiem)
_CONVERSION_RE = re.compile(
    rf"{_time('a')}\s+(?:is|was|=)\s+{_time('b')}",
    re.IGNORECASE)
# A bare meridiem time that cannot exist ("13:30 pm", "9:75 am").
_BARE_MERIDIEM_RE = re.compile(
    r"\b\d{1,2}:\d{2}\s*(?:a\.m\.|p\.m\.|am|pm)\b", re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _parse_time(groups: dict, prefix: str):
    """(minutes_of_day, has_meridiem, error) for one stated time."""
    hour = int(groups[prefix + "h"])
    minute = int(groups[prefix + "m"])
    meridiem = groups.get(prefix + "mer")
    shown = f"{hour}:{minute:02d}" + (
        f" {meridiem.lower().replace('.', '')}" if meridiem else "")
    if minute > 59:
        return None, bool(meridiem), f"{shown} does not exist"
    if meridiem:
        if not 1 <= hour <= 12:
            return None, True, f"{shown} does not exist"
        base = hour % 12
        if meridiem.lower().startswith("p"):
            base += 12
        return base * 60 + minute, True, None
    if hour > 23:
        return None, False, f"{shown} does not exist"
    return hour * 60 + minute, False, None


def _duration_minutes(groups: dict) -> float:
    if groups.get("dh") is not None:
        return float(groups["dh"]) * 60 + int(groups["dm"])
    if groups.get("dmin") is not None:
        return float(groups["dmin"])
    return float(groups["dhr"]) * 60


def _fmt_duration(minutes: float) -> str:
    total = round(minutes)
    hours, mins = divmod(total, 60)
    if hours and mins:
        return (f"{hours} hour{'s' if hours != 1 else ''} "
                f"{mins} minute{'s' if mins != 1 else ''}")
    if hours:
        return f"{hours} hour{'s' if hours != 1 else ''}"
    return f"{mins} minute{'s' if mins != 1 else ''}"


def _fmt_clock(minutes: int, meridiem: bool) -> str:
    hour, minute = divmod(minutes % 1440, 60)
    if not meridiem:
        return f"{hour:02d}:{minute:02d}"
    suffix = "pm" if hour >= 12 else "am"
    return f"{hour % 12 or 12}:{minute:02d} {suffix}"


def _invalid(claim: str, error: str) -> dict:
    return {"kind": "invalid_time", "claim": claim, "detail": error}


def _check_duration(claim: str, groups: dict) -> dict | None:
    start, start_mer, err = _parse_time(groups, "a")
    if err:
        return _invalid(claim, err)
    end, end_mer, err = _parse_time(groups, "b")
    if err:
        return _invalid(claim, err)
    if start_mer != end_mer:
        return None  # one meridiem only: half-day is a guess, skip
    claimed = _duration_minutes(groups)
    elapsed = (end - start) % 1440
    # Same start and end is 0 or a full day; both readings are real.
    candidates = {elapsed, 1440} if elapsed == 0 else {elapsed}
    tolerance = (max(5.0, claimed * 0.05)
                 if groups.get("approx") else 0.5)
    if any(abs(claimed - c) <= tolerance for c in candidates):
        return {"kind": None, "claim": claim}
    return {"kind": "wrong_duration", "claim": claim,
            "detail": (f"{_fmt_clock(start, start_mer)} to "
                       f"{_fmt_clock(end, end_mer)} is "
                       f"{_fmt_duration(elapsed)}, not "
                       f"{_fmt_duration(claimed)}")}


def _check_offset(claim: str, groups: dict, kind: str,
                  sign: int) -> dict:
    base, base_mer, err = _parse_time(groups, "a")
    if err:
        return _invalid(claim, err)
    claimed_at, claimed_mer, err = _parse_time(groups, "b")
    if err:
        return _invalid(claim, err)
    duration = _duration_minutes(groups)
    expected = round(base + sign * duration) % 1440
    # A claimed time without am/pm next to a meridiem base is read
    # either way ("ends at 1:15" after a morning start).
    candidates = {claimed_at}
    if base_mer and not claimed_mer and claimed_at < 720:
        candidates.add(claimed_at + 720)
    tolerance = 5 if groups.get("approx") else 0
    if any(min(abs(c - expected), 1440 - abs(c - expected))
           <= tolerance for c in candidates):
        return {"kind": None, "claim": claim}
    label = "ends" if kind == "wrong_end_time" else "starts"
    return {"kind": kind, "claim": claim,
            "detail": (f"{_fmt_duration(duration)} "
                       f"{'after' if sign > 0 else 'before'} "
                       f"{_fmt_clock(base, base_mer)} {label} at "
                       f"{_fmt_clock(expected, base_mer)}, not "
                       f"{_fmt_clock(claimed_at, claimed_mer)}")}


def _check_conversion(claim: str, groups: dict) -> dict | None:
    first, first_mer, err = _parse_time(groups, "a")
    if err:
        return _invalid(claim, err)
    second, second_mer, err = _parse_time(groups, "b")
    if err:
        return _invalid(claim, err)
    if first_mer == second_mer:
        return None  # same notation both sides: nothing to convert
    if first == second:
        return {"kind": None, "claim": claim}
    return {"kind": "wrong_clock_conversion", "claim": claim,
            "detail": (f"{_fmt_clock(first, first_mer)} is "
                       f"{_fmt_clock(first, second_mer)}, not "
                       f"{_fmt_clock(second, second_mer)}")}


def extract_clock_times(content: str) -> list[dict]:
    """Stated clock-time claims in one output, each checked."""
    found = []
    for regex in (_DURATION_RE, _END_RE, _OFFSET_RE, _CONVERSION_RE):
        for match in regex.finditer(content):
            found.append((regex, match))
    found.sort(key=lambda pair: pair[1].start())

    results = []
    covered: list[tuple[int, int]] = []
    for regex, match in found:
        if any(match.start() < end and start < match.end()
               for start, end in covered):
            continue  # same claim seen by two patterns
        claim = _preview(match.group(0))
        groups = match.groupdict()
        if regex is _DURATION_RE:
            result = _check_duration(claim, groups)
        elif regex is _END_RE:
            result = _check_offset(claim, groups, "wrong_end_time", 1)
        elif regex is _OFFSET_RE:
            after = groups["dir"].lower() == "after"
            result = _check_offset(
                claim, groups,
                "wrong_end_time" if after else "wrong_start_time",
                1 if after else -1)
        else:
            result = _check_conversion(claim, groups)
        if result is None:
            continue  # not a checkable claim; do not cover the span
        covered.append((match.start(), match.end()))
        results.append(result)

    # Bare impossible meridiem times outside any claim above.
    for match in _BARE_MERIDIEM_RE.finditer(content):
        if any(match.start() < end and start < match.end()
               for start, end in covered):
            continue
        text = match.group(0)
        hour, rest = text.split(":", 1)
        minute = int(rest[:2])
        if minute > 59 or not 1 <= int(hour) <= 12:
            results.append(_invalid(_preview(text),
                                    f"{text} does not exist"))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step clock-time issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_clock_times(step.content)
        results.append({
            "step": step,
            "clock_times_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def clock_times(traces, *, agent_name: str | None = None,
                tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated clock-time claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_clock_times = 0
    clock_times_checked = 0
    by_kind = {kind: 0 for kind in CLOCK_TIME_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "clock_times_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["clock_times_checked"]:
                steps_with_clock_times += 1
                clock_times_checked += result["clock_times_checked"]
                agent["clock_times_checked"] += (
                    result["clock_times_checked"])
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
                "clock_times_checked": result["clock_times_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"]
                                 for i in result["issues"]}),
                # Passed judging with a wrong clock claim is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["clock_times_checked"]
        by_agent.append({**agent, "clock_time_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["clock_time_error_rate"] is None,
                                 -(a["clock_time_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif clock_times_checked == 0:
        verdict = "no_clock_times"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_clock_times": steps_with_clock_times,
        "clock_times_checked": clock_times_checked,
        "clock_times_correct": clock_times_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "clock_time_error_rate": (
            round(total_errors / clock_times_checked, 3)
            if clock_times_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated clock-time claims in output steps (\"from 9:30 "
            "am to 11:15 am lasts 2 hours 15 minutes\", \"starts at "
            "9:30 am, lasts 90 minutes, ends at 11:15 am\", \"14:30 "
            "is 3:30 pm\") are recomputed. The judge checks that "
            "numbers appear in evidence, never does clock "
            "arithmetic, so a wrong duration or end time passes "
            "judging whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Overnight spans wrap past midnight. Only "
            "explicit forms stating both times (or a time and a "
            "duration) are checked; a bare \"at 9:30\" is not "
            "counted, and a duration claim needs am/pm on both "
            "times or neither. Correct claims are counted, so the "
            "rate is null -- not zero -- when none was stated. "
            "Seconds, time zones and spelled-out times are not "
            "parsed."),
    }
