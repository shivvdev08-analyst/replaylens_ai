"""Work-and-time audit: grounded times, wrong work rates.

The judge checks whether an answer's numbers appear in the
evidence. It never adds work rates. So "Asha can finish the work
alone in 10 days and Ravi can finish the work alone in 15 days,
so together they can finish the work in 5 days" passes judging
whenever 10, 15 and 5 are grounded somewhere -- even though rates
add (1/10 + 1/15 = 1/6 of the work per day), so together takes
6 days, not the average-like 5. No other audit parses work-rate
language: journeys recompute distance = speed x time for one
traveller, ratios split a total, proportions divide part by
whole; none combines two workers' rates or inverts efficiency.

This audit extracts stated work-and-time claims from output steps
and recomputes them:

- ``wrong_together_time`` -- two alone times stated, claimed
  together time is not 1 / (1/a + 1/b).
- ``wrong_efficiency_time`` -- "P% more efficient" divides the
  time by (1 + P/100), it does not subtract P% of it: 25% more
  efficient than a 10-day worker takes 8 days, not 7.5.
- ``wrong_work_done`` / ``wrong_work_remaining`` -- in D of an
  A-day job, D/A of the work is done (capped at 100%).
- ``wrong_workers_time`` -- more workers, proportionally less
  time (inverse proportion): 10 workers in 6 days means
  15 workers in 4 days, not 5 (and not 9).
- ``impossible_work_time`` -- together no faster than the
  fastest alone, more than 100% of the work done, or a
  non-positive time/worker count.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable work claim
has none checked, not a perfect score (``work_time_error_rate``
is null then). Rounding to the decimals shown is honoured and an
explicitly approximate claim ("about 6 days") gets a 5%
tolerance. Times convert exactly between minutes/hours/days/
weeks, so "alone in 12 hours and alone in 12 hours, together
in 0.25 days" is clean.

Honest scope: only explicit forms in one sentence are recomputed
-- two "alone in X" times plus a "together in Y" claim, an
efficiency percent with both workers' times, an alone time with
a stated percent done/remaining after D, or two worker counts
with both times. A bare "together in 6 days" states no alone
times and is not counted. Three or more named workers, workers
joining/leaving midway, pipes filling/draining, and spelled-out
numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
WORK_TIME_KINDS = ("wrong_together_time", "wrong_efficiency_time",
                   "wrong_work_done", "wrong_work_remaining",
                   "wrong_workers_time", "impossible_work_time")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)?\s*"
_UNIT = r"(?P<unit>minutes?|mins?|hours?|hrs?|days?|weeks?)"
_UNIT_MINUTES = {"minute": 1.0, "min": 1.0, "hour": 60.0, "hr": 60.0,
                 "day": 1440.0, "week": 10080.0}

_ALONE_RE = re.compile(
    rf"alone\s+in\s+{_APPROX}(?P<v>{_NUM})\s*{_UNIT}", re.IGNORECASE)
_ALONE_AFTER_RE = re.compile(
    rf"in\s+{_APPROX}(?P<v>{_NUM})\s*{_UNIT}\s+alone\b", re.IGNORECASE)
_TOGETHER_RE = re.compile(
    rf"together\b(?:(?!\bin\s+-?\d)[^.;])*?\bin\s+{_APPROX}(?P<v>{_NUM})\s*{_UNIT}",
    re.IGNORECASE)
_EFFICIENCY_RE = re.compile(
    rf"(?P<v>{_NUM})\s*(?:%|percent)\s+(?P<dir>more|less)\s+efficient",
    re.IGNORECASE)
_WHO_TAKES_RE = re.compile(
    rf"who\s+takes\s+{_APPROX}(?P<v>{_NUM})\s*{_UNIT}", re.IGNORECASE)
_SO_TAKES_RE = re.compile(
    rf"so\b(?:(?!\btakes\s)[^.;])*?\btakes\s+{_APPROX}(?P<v>{_NUM})\s*{_UNIT}",
    re.IGNORECASE)
_DONE_RE = re.compile(
    rf"in\s+(?P<d>{_NUM})\s*(?P<dunit>minutes?|mins?|hours?|hrs?|days?|weeks?)"
    rf"(?:(?!\bin\s+-?\d)[^.;])*?\b(?:completes?|finishes?|does|done)\s+"
    rf"{_APPROX}(?P<v>{_NUM})\s*(?:%|percent)", re.IGNORECASE)
_REMAINING_RE = re.compile(
    rf"in\s+(?P<d>{_NUM})\s*(?P<dunit>minutes?|mins?|hours?|hrs?|days?|weeks?)"
    rf"(?:(?!\bin\s+-?\d)[^.;])*?\b{_APPROX}(?P<v>{_NUM})\s*(?:%|percent)\s+"
    rf"(?:of\s+the\s+work\s+)?(?:remains?|remaining|left)\b",
    re.IGNORECASE)
_WORKERS_RE = re.compile(
    rf"(?P<n>{_NUM})\s+(?:workers?|men|women|people|persons?|labourers?|laborers?)"
    rf"\b(?:(?!\bin\s+-?\d)[^.;])*?\bin\s+{_APPROX}(?P<v>{_NUM})\s*{_UNIT}",
    re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _minutes(raw: str, unit: str) -> float:
    return (float(raw.replace(",", ""))
            * _UNIT_MINUTES[unit.lower().rstrip("s")])


def _in_unit(minutes: float, unit: str) -> float:
    return minutes / _UNIT_MINUTES[unit.lower().rstrip("s")]


def _verdict(claim: str, kind: str, claimed: float, raw: str,
             expected: float, label: str, suffix: str) -> dict:
    decimals = len(raw.lstrip("-").split(".")[1]) if "." in raw else 0
    tolerance = 0.5 * (10 ** -decimals)
    if re.search(r"\b(about|around|roughly|approximately)\b",
                 claim, re.IGNORECASE):
        tolerance = max(tolerance, abs(expected) * 0.05)
    if abs(claimed - expected) <= tolerance + 1e-9:
        return {"kind": None, "claim": claim}
    return {"kind": kind, "claim": claim,
            "detail": (f"{label} is {_fmt(expected)}{suffix}, "
                       f"not {_fmt(claimed)}{suffix}")}


def _impossible(claim: str, detail: str) -> dict:
    return {"kind": "impossible_work_time", "claim": claim,
            "detail": detail}


def _sentence_claims(sentence: str) -> list[dict]:
    results = []
    claim = _preview(sentence)
    alone = [(m.group("v"), m.group("unit"))
             for m in _ALONE_RE.finditer(sentence)]
    alone += [(m.group("v"), m.group("unit"))
              for m in _ALONE_AFTER_RE.finditer(sentence)]
    together = _TOGETHER_RE.search(sentence)

    # Two alone times + together claim: rates add.
    if len(alone) >= 2 and together:
        a = _minutes(*alone[0])
        b = _minutes(*alone[1])
        raw, unit = together.group("v"), together.group("unit")
        claimed = float(raw.replace(",", ""))
        if a <= 0 or b <= 0 or claimed <= 0:
            results.append(_impossible(
                claim, "a work time must be positive"))
        elif _minutes(raw, unit) >= min(a, b):
            expected = _in_unit(1 / (1 / a + 1 / b), unit)
            results.append(_impossible(
                claim,
                f"working together cannot be slower than the "
                f"fastest worker alone; together takes "
                f"{_fmt(expected)} {unit}, not {_fmt(claimed)} {unit}"))
        else:
            expected = _in_unit(1 / (1 / a + 1 / b), unit)
            results.append(_verdict(
                claim, "wrong_together_time", claimed, raw, expected,
                "the together time (rates add: 1/a + 1/b)",
                f" {unit}"))
        return results

    # Efficiency percent + base time + claimed time.
    eff = _EFFICIENCY_RE.search(sentence)
    who = _WHO_TAKES_RE.search(sentence)
    so = _SO_TAKES_RE.search(sentence)
    if eff and who and so:
        pct = float(eff.group("v").replace(",", ""))
        base = _minutes(who.group("v"), who.group("unit"))
        raw, unit = so.group("v"), so.group("unit")
        claimed = float(raw.replace(",", ""))
        factor = 1 + pct / 100 if eff.group("dir").lower() == "more" \
            else 1 - pct / 100
        if base <= 0 or claimed <= 0:
            results.append(_impossible(
                claim, "a work time must be positive"))
        elif factor <= 0:
            results.append(_impossible(
                claim,
                f"{_fmt(pct)}% less efficient means no work gets "
                f"done at all"))
        else:
            expected = _in_unit(base / factor, unit)
            results.append(_verdict(
                claim, "wrong_efficiency_time", claimed, raw,
                expected,
                "the time (efficiency divides time, it does not "
                "subtract a percent of it)", f" {unit}"))
        return results

    # Worker counts: inverse proportion.
    workers = list(_WORKERS_RE.finditer(sentence))
    if len(workers) >= 2:
        n1 = float(workers[0].group("n").replace(",", ""))
        t1 = _minutes(workers[0].group("v"), workers[0].group("unit"))
        n2 = float(workers[1].group("n").replace(",", ""))
        raw, unit = workers[1].group("v"), workers[1].group("unit")
        claimed = float(raw.replace(",", ""))
        if n1 <= 0 or n2 <= 0 or t1 <= 0 or claimed <= 0:
            results.append(_impossible(
                claim, "worker counts and times must be positive"))
        else:
            expected = _in_unit(t1 * n1 / n2, unit)
            results.append(_verdict(
                claim, "wrong_workers_time", claimed, raw, expected,
                "the time (workers and time are inversely "
                "proportional)", f" {unit}"))
        return results

    # Alone time + percent done / remaining after D.
    if len(alone) == 1:
        total = _minutes(*alone[0])
        for regex, kind, label in (
                (_DONE_RE, "wrong_work_done", "the work done"),
                (_REMAINING_RE, "wrong_work_remaining",
                 "the work remaining")):
            match = regex.search(sentence)
            if not match:
                continue
            elapsed = _minutes(match.group("d"), match.group("dunit"))
            raw = match.group("v")
            claimed = float(raw.replace(",", ""))
            if total <= 0 or elapsed < 0:
                results.append(_impossible(
                    claim, "a work time must be positive"))
            elif claimed > 100:
                results.append(_impossible(
                    claim,
                    f"more than 100% of the work cannot be "
                    f"{'done' if kind == 'wrong_work_done' else 'remaining'}"))
            else:
                done = min(elapsed / total, 1.0) * 100
                expected = done if kind == "wrong_work_done" \
                    else 100 - done
                results.append(_verdict(
                    claim, kind, claimed, raw, expected, label, "%"))
            break
    return results


def extract_work_time(content: str) -> list[dict]:
    """Stated work-and-time claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.!?])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step work-and-time issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_work_time(step.content)
        results.append({
            "step": step,
            "work_time_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def work_time(traces, *, agent_name: str | None = None,
              tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated work-and-time claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in WORK_TIME_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "work_time_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["work_time_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["work_time_claims_checked"]
                agent["work_time_claims_checked"] += result[
                    "work_time_claims_checked"]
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
                "work_time_claims_checked": result[
                    "work_time_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong work maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["work_time_claims_checked"]
        by_agent.append({**agent, "work_time_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["work_time_error_rate"] is None,
        -(a["work_time_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_work_time_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_work_time_claims": steps_with_claims,
        "work_time_claims_checked": claims_checked,
        "work_time_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "work_time_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated work-and-time claims in output steps are "
            "recomputed: together time from two alone times adds "
            "rates (1/10 + 1/15 = 1/6 of the work per day, so 6 "
            "days together, not 5), an efficiency percent divides "
            "the time (25% more efficient than a 10-day worker "
            "takes 8 days, not 7.5), percent done after D of an "
            "A-day job is D/A, and worker counts invert (10 "
            "workers in 6 days means 15 workers in 4 days). The "
            "judge checks that numbers appear in evidence, never "
            "adds work rates, so wrong work maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Only explicit forms in one sentence are "
            "checked; a bare \"together in 6 days\" is not "
            "counted. Together slower than the fastest alone, or "
            "more than 100% done, is impossible. Correct claims "
            "are counted, so the rate is null -- not zero -- when "
            "none was stated. Three or more named workers, "
            "joining/leaving midway and spelled-out numbers are "
            "not parsed."),
    }
