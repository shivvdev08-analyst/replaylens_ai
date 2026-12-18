"""Interest audit: grounded numbers, wrong interest maths.

The judge checks whether an answer's numbers appear in the evidence.
It never applies an interest formula. So "simple interest on 10000
rupees at 5% per year for 2 years is 800 rupees" passes judging
whenever 10000, 5, 2 and 800 are grounded somewhere -- even though
10000 x 5% x 2 is 1000. The arithmetic audit recomputes stated
expressions and percentages of a whole, but no stated expression
appears here: the formula is implied by the words "simple interest",
which is exactly the figure a reader borrows or invests against.

This audit extracts stated interest claims from output steps and
recomputes them (annual rate; time in years or months):

- ``wrong_simple_interest`` -- "simple interest on 10000 at 5% per
  year for 2 years is 800" (1000: P x r x t).
- ``wrong_compound_interest`` -- "10000 at 10% compound interest
  for 2 years earns interest of 2000" (2100: P x ((1+r)^t - 1);
  compounding annually unless half-yearly/quarterly/monthly is
  stated, which divides the rate and multiplies the periods).
- ``wrong_total_amount`` -- "10000 at 5% simple interest for
  2 years grows to 11500" (11000: principal + interest).
- ``impossible_interest`` -- negative interest claimed on a
  positive principal at a positive rate over positive time.

Correct claims are counted too, so the error rate has a denominator:
an agent that never states a checkable interest claim has none
checked, not a perfect score (``interest_error_rate`` is null then).
Rounding to the decimals shown is honoured ("...is 1025.50" style
claims, and a claim rounded to whole rupees) and an explicitly
approximate claim ("about 1000") gets a 5% tolerance. Currency
symbols/words are carried through for display only; amounts are
compared as plain numbers in whatever unit the answer uses.

Honest scope: only explicit forms stating principal, annual rate,
time, simple-vs-compound and the claimed interest or total are
recomputed. A bare "the rate is 5%" or "interest of 800" states
nothing checkable and is not counted. Monthly rates, EMI/loan
amortisation, fees, tax and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
INTEREST_KINDS = ("wrong_simple_interest", "wrong_compound_interest",
                  "wrong_total_amount", "impossible_interest")

_NUM = r"\d[\d,]*(?:\.\d+)?"
_CUR = r"(?:₹|Rs\.?|INR|\$|€|£)?\s*"
_CUR_WORD = r"(?:\s*(?:rupees?|dollars?|euros?|pounds?))?"
_APPROX = r"(?P<approx>about|around|roughly|approximately)?\s*"
# Annual rate only: a monthly rate is a different claim, not parsed.
_RATE = (rf"(?P<r>{_NUM})\s*%\s*"
         rf"(?:per\s+(?:year|annum)|p\.a\.|annually)?"
         rf"(?!\s*(?:per|a)\s+month)")
_TIME = (rf"(?P<t>{_NUM})\s*(?P<tu>years?|yrs?|months?)\b")
_FREQ = (r"(?:compounded\s+"
         r"(?P<freq>annually|half[-\s]yearly|semi[-\s]annually|"
         r"quarterly|monthly))?")
_PERIODS = {"annually": 1, "half-yearly": 2, "half yearly": 2,
            "semi-annually": 2, "semi annually": 2,
            "quarterly": 4, "monthly": 12}

# "simple interest on 10000 rupees at 5% per year for 2 years is 800"
_INTEREST_FIRST_RE = re.compile(
    rf"(?P<mode>simple|compound)\s+interest\s+on\s+"
    rf"{_CUR}(?P<p>{_NUM}){_CUR_WORD}\s+at\s+{_RATE}\s+for\s+{_TIME}"
    rf"(?:\s*,?\s*{_FREQ})?\s*,?\s*"
    rf"(?:is|equals?|comes?\s+to|will\s+be)\s+{_APPROX}"
    rf"{_CUR}(?P<c>-?{_NUM}){_CUR_WORD}",
    re.IGNORECASE)
# "10000 at 5% simple interest for 2 years earns interest of 800" /
# "10000 at 10% compound interest, compounded quarterly, for 2 years
#  grows to 12155.06"
_PRINCIPAL_FIRST_RE = re.compile(
    rf"{_CUR}(?P<p>{_NUM}){_CUR_WORD}\s+"
    rf"(?:invested\s+|borrowed\s+|deposited\s+)?at\s+{_RATE}\s+"
    rf"(?P<mode>simple|compound)\s+interest"
    rf"(?:\s*,?\s*{_FREQ})?\s*,?\s+for\s+{_TIME}\s*,?\s*"
    rf"(?:(?P<total>grows?\s+to|amounts?\s+to|becomes?|"
    rf"will\s+be\s+worth|is\s+worth|total\s+(?:amount\s+)?is)|"
    rf"(?:earns?|yields?|gives?|accrues?)\s+"
    rf"(?:an?\s+)?interest\s+of|interest\s+is)\s+{_APPROX}"
    rf"{_CUR}(?P<c>-?{_NUM}){_CUR_WORD}",
    re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _expected(groups: dict) -> tuple[float, float]:
    """(interest, total) for the stated principal/rate/time/mode."""
    principal = float(groups["p"].replace(",", ""))
    rate = float(groups["r"].replace(",", "")) / 100.0
    years = float(groups["t"].replace(",", ""))
    if groups["tu"].lower().startswith("month"):
        years /= 12.0
    if groups["mode"].lower() == "simple":
        interest = principal * rate * years
    else:
        freq = (groups.get("freq") or "annually").lower()
        periods = _PERIODS[freq]
        interest = principal * (
            (1 + rate / periods) ** (periods * years) - 1)
    return interest, principal + interest


def _check(claim: str, groups: dict) -> dict:
    principal = float(groups["p"].replace(",", ""))
    rate = float(groups["r"].replace(",", ""))
    interest, total = _expected(groups)
    is_total = bool(groups.get("total"))
    expected = total if is_total else interest
    claimed_raw = groups["c"]
    claimed = float(claimed_raw.replace(",", ""))
    if claimed < 0 and principal > 0 and rate > 0:
        return {"kind": "impossible_interest", "claim": claim,
                "detail": ("negative interest on a positive principal "
                           f"at a positive rate; it is {_fmt(expected)}")}
    decimals = (len(claimed_raw.lstrip("-").split(".")[1])
                if "." in claimed_raw else 0)
    tolerance = 0.5 * (10 ** -decimals)
    if groups.get("approx"):
        tolerance = max(tolerance, abs(expected) * 0.05)
    if abs(claimed - expected) <= tolerance + 1e-9:
        return {"kind": None, "claim": claim}
    if is_total:
        kind = "wrong_total_amount"
        label = "the total amount"
    elif groups["mode"].lower() == "simple":
        kind = "wrong_simple_interest"
        label = "the simple interest"
    else:
        kind = "wrong_compound_interest"
        label = "the compound interest"
    return {"kind": kind, "claim": claim,
            "detail": (f"{label} is {_fmt(expected)}, "
                       f"not {claimed_raw}")}


def extract_interest(content: str) -> list[dict]:
    """Stated interest claims in one output, each checked."""
    found = []
    for regex in (_INTEREST_FIRST_RE, _PRINCIPAL_FIRST_RE):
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
        results.append(_check(_preview(match.group(0)),
                              match.groupdict()))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step interest issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_interest(step.content)
        results.append({
            "step": step,
            "interest_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def interest(traces, *, agent_name: str | None = None,
             tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated interest claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in INTEREST_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "interest_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["interest_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["interest_claims_checked"]
                agent["interest_claims_checked"] += (
                    result["interest_claims_checked"])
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
                "interest_claims_checked":
                    result["interest_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong interest is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["interest_claims_checked"]
        by_agent.append({**agent, "interest_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["interest_error_rate"] is None,
                                 -(a["interest_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_interest_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_interest_claims": steps_with_claims,
        "interest_claims_checked": claims_checked,
        "interest_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "interest_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated interest claims in output steps (\"simple "
            "interest on 10000 at 5% per year for 2 years is 800\", "
            "\"10000 at 10% compound interest for 2 years grows to "
            "12000\") are recomputed from principal, annual rate "
            "and time -- simple P x r x t, compound "
            "P x ((1 + r/n)^(n x t) - 1). The judge checks that "
            "numbers appear in evidence, never applies the "
            "formula, so wrong interest passes judging whenever "
            "its numbers are grounded -- judge_passed=true on a "
            "worst step is exactly that case. Only explicit forms "
            "stating principal, rate, time, simple-vs-compound "
            "and the claimed interest or total are checked; a "
            "bare rate is not counted. Correct claims are "
            "counted, so the rate is null -- not zero -- when "
            "none was stated. Monthly rates, EMI amortisation "
            "and spelled-out numbers are not parsed."),
    }
