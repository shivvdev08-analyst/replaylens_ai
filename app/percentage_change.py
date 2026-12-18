"""Percentage-change audit: grounded numbers, wrong-base percent.

The judge checks whether an answer's numbers appear in the evidence.
It never computes (new - old) / old. So "revenue grew from 80 to
100, a 20% increase" passes judging whenever 80, 100 and 20 are
grounded somewhere -- even though the increase is 25%: 20 is the
change divided by the *new* value, the classic wrong-base trap.
The proportions audit recomputes part/whole shares; it does not
parse change language.

This audit extracts stated percentage-change claims from output
steps and recomputes them against the starting value:

- ``wrong_percentage_change`` -- claimed percent is not
  (new - old) / old (including the wrong-base version).
- ``wrong_direction`` -- claimed an increase when the value fell,
  or a decrease when it rose.
- ``impossible_percentage_change`` -- a percentage change from a
  zero base (undefined), or a decrease above 100% while the new
  value is still zero or positive.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable percentage
change has none checked, not a perfect score
(``percentage_change_error_rate`` is null then). Rounding to the
decimals shown is honoured and an explicitly approximate claim
("about 25%") gets a 5% tolerance.

Honest scope: only explicit forms stating both values and the
claimed percent are recomputed -- "from A to B, a X% increase",
"increased by X% from A to B", "A is X% more/less than B". A bare
"sales rose 20%" states no base and is not counted. Percentage
points, successive/compound changes, negative starting values and
spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
PERCENTAGE_CHANGE_KINDS = ("wrong_percentage_change", "wrong_direction",
                           "impossible_percentage_change")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_CUR = r"[$₹€£]?\s*"
def _pct(suffix: str = "") -> str:
    return (rf"(?P<approx{suffix}>about|around|roughly|approximately)?"
            rf"\s*(?P<pct{suffix}>{_NUM})\s*(?:%|percent)")


_PCT = _pct()
_FROM_TO = (rf"from\s+{_CUR}(?P<old>{_NUM})\s*(?:[a-zA-Z]+\s+)?to\s+"
            rf"{_CUR}(?P<new>{_NUM})")
_UP_NOUN = r"(?:increase|rise|growth|gain|jump|surge|climb)"
_DOWN_NOUN = r"(?:decrease|fall|drop|decline|reduction|loss|shrinkage)"
_UP_VERB = (r"(?:increased|grew|rose|climbed|jumped|gained|surged|"
            r"went\s+up)")
_DOWN_VERB = (r"(?:decreased|fell|dropped|declined|shrank|lost|"
              r"went\s+down)")

_PATTERNS = [
    # "grew from 80 to 100, a 20% increase" / "from 80 to 100, up 25%"
    (re.compile(
        rf"{_FROM_TO}[^.]{{0,40}}?{_PCT}\s+"
        rf"(?P<dir>{_UP_NOUN}|{_DOWN_NOUN})\b", re.IGNORECASE), "from_to"),
    # "from 80 to 100, an increase of 20%"
    (re.compile(
        rf"{_FROM_TO}[^.]{{0,40}}?(?P<dir>{_UP_NOUN}|{_DOWN_NOUN})\s+"
        rf"of\s+{_PCT}", re.IGNORECASE), "from_to"),
    # "increased by 20% from 80 to 100" / "a 20% increase, from 80 to 100"
    (re.compile(
        rf"(?:(?P<dir>{_UP_VERB}|{_DOWN_VERB})\s+by\s+{_pct('a')}"
        rf"|{_pct('b')}\s+(?P<dir2>{_UP_NOUN}|{_DOWN_NOUN}))"
        rf"[^.]{{0,40}}?{_FROM_TO}", re.IGNORECASE), "from_to"),
    # "120 is 50% more than 80" / "80 is 20% less than 100"
    (re.compile(
        rf"{_CUR}(?P<new>{_NUM})\s+is\s+{_PCT}\s+"
        rf"(?P<dir>more|higher|greater|less|lower|fewer)\s+than\s+"
        rf"{_CUR}(?P<old>{_NUM})", re.IGNORECASE), "more_less"),
]

_UP_WORDS = {"increase", "rise", "growth", "gain", "jump", "surge",
             "climb", "increased", "grew", "rose", "climbed", "jumped",
             "gained", "surged", "more", "higher", "greater"}


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt_pct(value: float) -> str:
    if value == int(value):
        return f"{int(value)}%"
    return f"{value:.2f}".rstrip("0").rstrip(".") + "%"


def _fmt_num(value: float) -> str:
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _check(claim: str, groups: dict) -> dict:
    old = float(groups["old"].replace(",", ""))
    new = float(groups["new"].replace(",", ""))
    pct_raw = (groups.get("pct") or groups.get("pcta")
               or groups["pctb"]).replace(",", "")
    claimed_mag = abs(float(pct_raw))
    direction = (groups.get("dir") or groups.get("dir2") or "").lower()
    direction = " ".join(direction.split())
    up = direction in _UP_WORDS or direction == "went up"
    claimed = claimed_mag if up else -claimed_mag
    decimals = len(pct_raw.lstrip("-").split(".")[1]) \
        if "." in pct_raw else 0

    if old < 0:
        return {"kind": None, "claim": claim, "skip": True}
    if old == 0:
        if new == 0 and claimed == 0:
            return {"kind": None, "claim": claim}
        return {"kind": "impossible_percentage_change", "claim": claim,
                "detail": (f"a percentage change from 0 to "
                           f"{_fmt_num(new)} is undefined; the change "
                           f"is {_fmt_num(new - old)}, not "
                           f"{_fmt_pct(claimed_mag)}")}
    expected = (new - old) / old * 100

    if claimed < -100 and new >= 0:
        return {"kind": "impossible_percentage_change", "claim": claim,
                "detail": (f"a decrease above 100% would take "
                           f"{_fmt_num(old)} below zero; the change "
                           f"to {_fmt_num(new)} is "
                           f"{_fmt_pct(abs(expected))}")}
    tolerance = 0.5 * (10 ** -decimals)
    if re.search(r"\b(about|around|roughly|approximately)\b",
                 claim, re.IGNORECASE):
        tolerance = max(tolerance, abs(expected) * 0.05)
    if abs(claimed - expected) <= tolerance + 1e-9:
        return {"kind": None, "claim": claim}
    word = "increase" if expected > 0 else "decrease"
    if expected != 0 and (claimed > 0) != (expected > 0) \
            and claimed != 0:
        return {"kind": "wrong_direction", "claim": claim,
                "detail": (f"{_fmt_num(old)} to {_fmt_num(new)} is a "
                           f"{_fmt_pct(abs(expected))} {word}, not an "
                           f"{'increase' if claimed > 0 else 'decrease'}")}
    return {"kind": "wrong_percentage_change", "claim": claim,
            "detail": (f"the change from {_fmt_num(old)} to "
                       f"{_fmt_num(new)} is "
                       f"{_fmt_pct(abs(expected))}"
                       f"{' ' + word if expected else ''}, not "
                       f"{_fmt_pct(claimed_mag)}")}


def extract_percentage_change(content: str) -> list[dict]:
    """Stated percentage-change claims in one output, each checked."""
    found = []
    for regex, _form in _PATTERNS:
        for match in regex.finditer(content):
            found.append(match)
    found.sort(key=lambda m: m.start())

    results = []
    covered: list[tuple[int, int]] = []
    for match in found:
        if any(match.start() < end and start < match.end()
               for start, end in covered):
            continue  # same claim seen by two patterns
        covered.append((match.start(), match.end()))
        checked = _check(_preview(match.group(0)), match.groupdict())
        if not checked.pop("skip", False):
            results.append(checked)
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step percentage-change issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_percentage_change(step.content)
        results.append({
            "step": step,
            "percentage_change_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def percentage_change(traces, *, agent_name: str | None = None,
                      tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated percentage changes."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in PERCENTAGE_CHANGE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "percentage_change_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["percentage_change_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "percentage_change_claims_checked"]
                agent["percentage_change_claims_checked"] += result[
                    "percentage_change_claims_checked"]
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
                "percentage_change_claims_checked": result[
                    "percentage_change_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with a wrong percent is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["percentage_change_claims_checked"]
        by_agent.append({**agent, "percentage_change_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["percentage_change_error_rate"] is None,
        -(a["percentage_change_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_percentage_change_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_percentage_change_claims": steps_with_claims,
        "percentage_change_claims_checked": claims_checked,
        "percentage_change_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "percentage_change_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated percentage-change claims in output steps "
            "(\"grew from 80 to 100, a 20% increase\", \"increased "
            "by 20% from 80 to 100\", \"120 is 50% more than 80\") "
            "are recomputed as (new - old) / old -- the base is "
            "the starting value, so 80 to 100 is a 25% increase, "
            "not 20%. The judge checks that numbers appear in "
            "evidence, never divides the change by the starting "
            "value, so a wrong-base percent passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Only explicit forms stating both values and "
            "the claimed percent are checked; a bare \"sales rose "
            "20%\" is not counted. A claimed increase when the "
            "value fell is the wrong direction, and a percentage "
            "change from zero or a decrease above 100% to a "
            "non-negative value is impossible. Correct claims are "
            "counted, so the rate is null -- not zero -- when "
            "none was stated. Percentage points, successive "
            "changes and spelled-out numbers are not parsed."),
    }
