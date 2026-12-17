"""Proportion audit: grounded numbers, wrong share of the whole.

The judge checks whether an answer's numbers appear in the evidence.
It never divides them. So "3 out of 4 teams replied, which is 50%"
passes judging whenever 50 is grounded somewhere -- even though
3/4 is 75%. The arithmetic audit recomputes stated expressions and
percent-of claims; it never converts a part/whole count or a
fraction into the percentage (or decimal) the answer claims for it.

This audit extracts stated proportions from output steps and
recomputes them:

- ``wrong_proportion`` -- "3 out of 4 is 50%", "1 in 4 (50%)",
  "50% (3 out of 4)" where part/whole is not the claimed percent.
- ``wrong_fraction`` -- "3/4 is 50%", "75% is 2/3", "3/4 = 0.5"
  where the fraction is not the claimed percent/decimal/fraction.
- ``impossible_proportion`` -- a part larger than its whole stated
  as a share ("5 out of 4 is 125%"), or a zero whole ("3 out of 0
  is 0%"): the arithmetic may divide, but no such share exists.

Correct proportions are counted too, so the error rate has a
denominator: an agent that never states one has none checked, not a
perfect score (``proportion_error_rate`` is null then).

Honest scope: only explicit forms stating part, whole and the
claimed share are recomputed; a bare "50% replied" states no counts
and is not counted, and "3 out of 4 stars" with no claimed share is
not counted either. Rounding to the claimed decimals is honoured
("1/3 is 33%" is clean), about/roughly widens tolerance to 5%.
Dates ("12/05/2026"), ratios ("3:1", whose share of the total is a
different claim), odds and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
PROPORTION_KINDS = ("wrong_proportion", "wrong_fraction",
                    "impossible_proportion")

_NUM = r"\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|approximately|approx\.?|roughly|around|nearly|almost|~|≈)"
# Optional bare noun after a count ("3 teams out of 4 teams"), never
# the grammar words that would swallow the claim itself.
_NOUN = (r"(?:\s+(?!(?:is|was|are|were|out|in|of|which|equals?)\b)"
         r"[a-z][a-z-]{1,20})?")
# How a claimed share attaches: "is 50%", "= 50%", ", which is 50%",
# "(50%)", "— 50%".
_LINK = (r"(?:\s*,\s*(?:which\s+)?(?:is|was|equals?|=)\s+"
         r"|\s+(?:is|was|equals?)\s+|\s*=\s*|\s*\(\s*|\s*[—–-]\s*)")
_PCT = rf"(?P<approx>{_APPROX}\s+)?(?P<p>{_NUM})\s*%\)?"
_DEC = rf"(?P<approx2>{_APPROX}\s+)?(?P<dec>0?\.\d+|1\.0+)(?![\d%a-z])"

# A short verb phrase may sit between the counts and the share:
# "3 out of 4 teams replied, which is 50%". No sentence boundary is
# allowed inside it, so a share in the next sentence never attaches.
_MID = r"(?:\s+[a-z][a-z-]*){0,3}?"
_OUT_OF_RE = re.compile(
    rf"(?P<a>{_NUM}){_NOUN}\s+out\s+of\s+(?P<b>{_NUM}){_NOUN}{_MID}"
    rf"{_LINK}(?:{_PCT}|{_DEC})", re.IGNORECASE)
_IN_RE = re.compile(
    rf"(?P<a>{_NUM})\s+in\s+(?P<b>{_NUM}){_NOUN}{_MID}"
    rf"{_LINK}(?:{_PCT}|{_DEC})", re.IGNORECASE)
_FRACTION_RE = re.compile(
    rf"(?<!\d)(?P<a>{_NUM})\s*/\s*(?P<b>{_NUM})(?!\s*/)"
    rf"{_LINK}(?:{_PCT}|{_DEC})", re.IGNORECASE)
# Claimed share first: "75% (3 out of 4)", "50% — 1 in 4".
_PCT_FIRST_RE = re.compile(
    rf"(?P<p>{_NUM})\s*%\s*(?:\(\s*|[—–-]\s*|,\s*)"
    rf"(?:(?P<a>{_NUM}){_NOUN}\s+out\s+of\s+(?P<b>{_NUM})"
    rf"|(?P<a2>{_NUM})\s+in\s+(?P<b2>{_NUM})"
    rf"|(?P<a3>{_NUM})\s*/\s*(?P<b3>{_NUM})(?!\s*/))",
    re.IGNORECASE)
# Percent stated as a fraction: "75% is 2/3".
_PCT_AS_FRACTION_RE = re.compile(
    rf"(?P<p>{_NUM})\s*%\s+(?:is|was|equals?|=)\s+"
    rf"(?P<a>{_NUM})\s*/\s*(?P<b>{_NUM})(?!\s*/)", re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _value(raw: str) -> float:
    return float(raw.replace(",", ""))


def _fmt(value: float) -> str:
    text = f"{value:,.4f}".rstrip("0").rstrip(".")
    return text if text not in ("-0", "") else "0"


def extract_proportions(content: str) -> list[dict]:
    """Stated proportions in one output, each checked."""
    # (match, kind, part, whole, claimed_percent, claimed_raw, approx)
    found = []
    for regex, kind in ((_OUT_OF_RE, "wrong_proportion"),
                        (_IN_RE, "wrong_proportion"),
                        (_FRACTION_RE, "wrong_fraction")):
        for match in regex.finditer(content):
            if match.group("p") is not None:
                claimed = _value(match.group("p"))
                raw, approx = match.group("p"), match.group("approx")
            else:
                claimed = _value(match.group("dec")) * 100
                raw, approx = match.group("dec"), match.group("approx2")
            found.append((match, kind, _value(match.group("a")),
                          _value(match.group("b")), claimed, raw,
                          bool(approx)))
    for match in _PCT_FIRST_RE.finditer(content):
        part = next(match.group(g) for g in ("a", "a2", "a3")
                    if match.group(g) is not None)
        whole = next(match.group(g) for g in ("b", "b2", "b3")
                     if match.group(g) is not None)
        kind = ("wrong_fraction" if match.group("a3") is not None
                else "wrong_proportion")
        found.append((match, kind, _value(part), _value(whole),
                      _value(match.group("p")), match.group("p"),
                      False))
    for match in _PCT_AS_FRACTION_RE.finditer(content):
        found.append((match, "wrong_fraction",
                      _value(match.group("a")),
                      _value(match.group("b")),
                      _value(match.group("p")), match.group("p"),
                      False))
    found.sort(key=lambda item: item[0].start())

    results = []
    covered_until = -1
    for match, kind, part, whole, claimed, raw, approx in found:
        if match.start() < covered_until:
            continue  # same claim seen by two patterns
        covered_until = match.end()
        claim = _preview(match.group(0))
        if whole == 0:
            results.append({
                "kind": "impossible_proportion", "claim": claim,
                "detail": "the whole is 0, so no share of it exists"})
            continue
        expected = part / whole * 100
        if kind == "wrong_proportion" and part > whole:
            results.append({
                "kind": "impossible_proportion", "claim": claim,
                "detail": (f"the part ({_fmt(part)}) is larger than "
                           f"the whole ({_fmt(whole)}), so it cannot "
                           f"be a share of it")})
            continue
        # Rounding to the claimed decimals is honoured (a decimal
        # claim's last place is a hundredth of a percent); an
        # explicitly approximate claim gets 5% tolerance.
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        scale = 100 if claimed <= 100 and "." in raw and \
            _value(raw) <= 1 and "%" not in match.group(0) else 1
        tolerance = 0.5 * 10 ** -decimals * scale + 1e-9
        if approx:
            tolerance = max(tolerance, abs(expected) * 0.05)
        if abs(claimed - expected) <= tolerance:
            results.append({"kind": None, "claim": claim})
            continue
        results.append({
            "kind": kind, "claim": claim,
            "detail": (f"{_fmt(part)}/{_fmt(whole)} is "
                       f"{_fmt(round(expected, 4))}%, not "
                       f"{_fmt(claimed)}%")})
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step proportion issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_proportions(step.content)
        results.append({
            "step": step,
            "proportions_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def proportions(traces, *, agent_name: str | None = None,
                tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated proportions."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_proportions = 0
    proportions_checked = 0
    by_kind = {kind: 0 for kind in PROPORTION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "proportions_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["proportions_checked"]:
                steps_with_proportions += 1
                proportions_checked += result["proportions_checked"]
                agent["proportions_checked"] += \
                    result["proportions_checked"]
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
                "proportions_checked": result["proportions_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"]
                                 for i in result["issues"]}),
                # Passed judging with a wrong share is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["proportions_checked"]
        by_agent.append({**agent, "proportion_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["proportion_error_rate"] is None,
                                 -(a["proportion_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif proportions_checked == 0:
        verdict = "no_proportions"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_proportions": steps_with_proportions,
        "proportions_checked": proportions_checked,
        "proportions_correct": proportions_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "proportion_error_rate": (
            round(total_errors / proportions_checked, 3)
            if proportions_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated proportions in output steps (\"3 out of 4 is "
            "50%\", \"1 in 4 (50%)\", \"3/4 = 0.5\", \"75% is 2/3\") "
            "are recomputed as part/whole. The judge checks that "
            "numbers appear in evidence, never the share they make, "
            "so a wrong proportion passes judging whenever the "
            "numbers are grounded -- judge_passed=true on a worst "
            "step is exactly that case. A part larger than its "
            "whole, or a zero whole, is impossible_proportion. "
            "Only explicit forms stating part, whole and claimed "
            "share are checked; a bare \"50% replied\" or \"3 out "
            "of 4 stars\" is not counted, and dates, ratios and "
            "odds are not parsed. Correct proportions are counted, "
            "so the rate is null -- not zero -- when none was "
            "stated. Rounding to the claimed decimals is honoured; "
            "spelled-out numbers are not parsed."),
    }
