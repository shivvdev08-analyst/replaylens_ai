"""Pricing audit: grounded numbers, wrong discount/tax maths.

The judge checks whether an answer's numbers appear in the evidence.
It never applies a percentage to a price. So "a 20% discount on 1000
rupees means you pay 850 rupees" passes judging whenever 20, 1000 and
850 are grounded somewhere -- even though 20% off 1000 is 800. The
arithmetic audit recomputes stated percent-of expressions, but no
stated expression appears here: the formula is implied by the words
"discount" / "GST", which is exactly the figure a shopper pays.

This audit extracts stated pricing claims from output steps and
recomputes them:

- ``wrong_discount_amount`` -- "a 20% discount on 1000 saves 150"
  (200: price x rate).
- ``wrong_discounted_price`` -- "1000 with a 20% discount costs 850"
  (800: price x (1 - rate)).
- ``wrong_tax_amount`` -- "18% GST on 1000 is 150" (180: price x rate;
  tax/GST/VAT are the same claim shape).
- ``wrong_total_with_tax`` -- "1000 plus 18% GST totals 1150"
  (1180: price x (1 + rate)).
- ``impossible_pricing`` -- a discount above 100%, or a negative
  claimed amount.

Correct claims are counted too, so the error rate has a denominator:
an agent that never states a checkable pricing claim has none
checked, not a perfect score (``pricing_error_rate`` is null then).
Rounding to the decimals shown is honoured and an explicitly
approximate claim ("about 800") gets a 5% tolerance. Currency
symbols/words are carried through for display only; amounts are
compared as plain numbers in whatever unit the answer uses.

Honest scope: only explicit forms stating price, rate and the claimed
amount/final price are recomputed. A bare "20% off" or "GST applies"
states nothing checkable and is not counted. Successive discounts,
tax-inclusive reverse calculation ("1180 including 18% GST means the
base is ..."), fees, shipping and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
PRICING_KINDS = ("wrong_discount_amount", "wrong_discounted_price",
                 "wrong_tax_amount", "wrong_total_with_tax",
                 "impossible_pricing")

_NUM = r"\d[\d,]*(?:\.\d+)?"
_CUR = r"(?:₹|Rs\.?|INR|\$|€|£)?\s*"
_CUR_WORD = r"(?:\s*(?:rupees?|dollars?|euros?|pounds?))?"
_APPROX = r"(?P<approx>about|around|roughly|approximately)?\s*"
_PRICE = rf"{_CUR}(?P<p>{_NUM}){_CUR_WORD}"
_RATE = rf"(?P<r>{_NUM})\s*%"
_CLAIMED = rf"{_APPROX}{_CUR}(?P<c>-?{_NUM}){_CUR_WORD}"
_TAX = r"(?:GST|VAT|sales\s+tax|tax)"

# Each pattern states price + rate + claimed figure; the tag says
# which figure was claimed. Order does not matter: overlapping
# matches of the same claim are de-duplicated by span.
_PATTERNS = [
    # "a 20% discount on 1000 rupees saves/is 150"
    (re.compile(
        rf"(?:an?\s+)?{_RATE}\s+discount\s+on\s+{_PRICE}\s*,?\s*"
        rf"(?:saves?|is|equals?|comes?\s+to)\s+{_CLAIMED}",
        re.IGNORECASE), "discount_amount"),
    # "discount of 20% on 1000 rupees is 150"
    (re.compile(
        rf"discount\s+of\s+{_RATE}\s+on\s+{_PRICE}\s*,?\s*"
        rf"(?:saves?|is|equals?|comes?\s+to)\s+{_CLAIMED}",
        re.IGNORECASE), "discount_amount"),
    # "a 20% discount on 1000 rupees means you pay 850" /
    # "after a 20% discount, 1000 rupees becomes 850"
    (re.compile(
        rf"(?:after\s+)?(?:an?\s+)?{_RATE}\s+discount\s+on\s+{_PRICE}"
        rf"\s*,?\s*(?:means\s+)?(?:you\s+pay|the\s+final\s+price\s+is|"
        rf"final\s+price\s+is|it\s+costs?|costs?|becomes?|comes?\s+to)"
        rf"\s+{_CLAIMED}",
        re.IGNORECASE), "discounted_price"),
    (re.compile(
        rf"after\s+(?:an?\s+)?{_RATE}\s+discount\s*,?\s+{_PRICE}\s+"
        rf"(?:becomes?|costs?|comes?\s+to|is)\s+{_CLAIMED}",
        re.IGNORECASE), "discounted_price"),
    # "1000 rupees with a 20% discount costs / you pay 850"
    (re.compile(
        rf"{_PRICE}\s+with\s+(?:an?\s+)?{_RATE}\s+discount\s*,?\s*"
        rf"(?:costs?|becomes?|comes?\s+to|you\s+pay|is)\s+{_CLAIMED}",
        re.IGNORECASE), "discounted_price"),
    # "18% GST on 1000 rupees is 150"
    (re.compile(
        rf"{_RATE}\s+{_TAX}\s+on\s+{_PRICE}\s*,?\s*"
        rf"(?:is|equals?|comes?\s+to)\s+{_CLAIMED}",
        re.IGNORECASE), "tax_amount"),
    # "GST of 18% on 1000 rupees is 150" /
    # "tax on 1000 rupees at 18% is 150"
    (re.compile(
        rf"{_TAX}\s+of\s+{_RATE}\s+on\s+{_PRICE}\s*,?\s*"
        rf"(?:is|equals?|comes?\s+to)\s+{_CLAIMED}",
        re.IGNORECASE), "tax_amount"),
    (re.compile(
        rf"{_TAX}\s+on\s+{_PRICE}\s+at\s+{_RATE}\s*,?\s*"
        rf"(?:is|equals?|comes?\s+to)\s+{_CLAIMED}",
        re.IGNORECASE), "tax_amount"),
    # "1000 rupees plus 18% GST totals/is 1150" /
    # "1000 rupees with 18% tax costs 1150"
    (re.compile(
        rf"{_PRICE}\s+(?:plus|with)\s+{_RATE}\s+{_TAX}\s*,?\s*"
        rf"(?:totals?|costs?|comes?\s+to|is|becomes?)\s+{_CLAIMED}",
        re.IGNORECASE), "total_with_tax"),
    # "adding 18% GST to 1000 rupees gives/totals 1150"
    (re.compile(
        rf"adding\s+{_RATE}\s+{_TAX}\s+to\s+{_PRICE}\s*,?\s*"
        rf"(?:gives?|totals?|comes?\s+to|is)\s+{_CLAIMED}",
        re.IGNORECASE), "total_with_tax"),
]

_LABELS = {
    "discount_amount": ("wrong_discount_amount", "the discount"),
    "discounted_price": ("wrong_discounted_price",
                         "the discounted price"),
    "tax_amount": ("wrong_tax_amount", "the tax"),
    "total_with_tax": ("wrong_total_with_tax", "the total with tax"),
}


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _check(claim: str, groups: dict, claim_type: str) -> dict:
    price = float(groups["p"].replace(",", ""))
    rate = float(groups["r"].replace(",", ""))
    claimed_raw = groups["c"]
    claimed = float(claimed_raw.replace(",", ""))
    if claim_type in ("discount_amount", "tax_amount"):
        expected = price * rate / 100.0
    elif claim_type == "discounted_price":
        expected = price * (1 - rate / 100.0)
    else:
        expected = price * (1 + rate / 100.0)
    if claimed < 0:
        return {"kind": "impossible_pricing", "claim": claim,
                "detail": (f"a negative amount; it is "
                           f"{_fmt(expected)}")}
    if rate > 100 and claim_type.startswith("discount"):
        return {"kind": "impossible_pricing", "claim": claim,
                "detail": (f"a discount above 100% ({_fmt(rate)}%) "
                           f"cannot be taken off a price")}
    decimals = (len(claimed_raw.lstrip("-").split(".")[1])
                if "." in claimed_raw else 0)
    tolerance = 0.5 * (10 ** -decimals)
    if groups.get("approx"):
        tolerance = max(tolerance, abs(expected) * 0.05)
    if abs(claimed - expected) <= tolerance + 1e-9:
        return {"kind": None, "claim": claim}
    kind, label = _LABELS[claim_type]
    return {"kind": kind, "claim": claim,
            "detail": f"{label} is {_fmt(expected)}, not {claimed_raw}"}


def extract_pricing(content: str) -> list[dict]:
    """Stated pricing claims in one output, each checked."""
    found = []
    for regex, claim_type in _PATTERNS:
        for match in regex.finditer(content):
            found.append((match, claim_type))
    found.sort(key=lambda pair: pair[0].start())

    results = []
    covered: list[tuple[int, int]] = []
    for match, claim_type in found:
        if any(match.start() < end and start < match.end()
               for start, end in covered):
            continue  # same claim seen by two patterns
        covered.append((match.start(), match.end()))
        results.append(_check(_preview(match.group(0)),
                              match.groupdict(), claim_type))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step pricing issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_pricing(step.content)
        results.append({
            "step": step,
            "pricing_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def pricing(traces, *, agent_name: str | None = None,
            tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated discount/tax claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in PRICING_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "pricing_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["pricing_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["pricing_claims_checked"]
                agent["pricing_claims_checked"] += (
                    result["pricing_claims_checked"])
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
                "pricing_claims_checked":
                    result["pricing_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong pricing is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["pricing_claims_checked"]
        by_agent.append({**agent, "pricing_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["pricing_error_rate"] is None,
                                 -(a["pricing_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_pricing_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_pricing_claims": steps_with_claims,
        "pricing_claims_checked": claims_checked,
        "pricing_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "pricing_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated pricing claims in output steps (\"a 20% discount "
            "on 1000 means you pay 850\", \"1000 plus 18% GST totals "
            "1150\") are recomputed -- discount/tax is price x rate, "
            "the discounted price is price x (1 - rate) and the "
            "total with tax is price x (1 + rate). The judge checks "
            "that numbers appear in evidence, never applies a "
            "percentage to a price, so wrong pricing passes judging "
            "whenever its numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. Only explicit "
            "forms stating price, rate and the claimed amount or "
            "final price are checked; a bare \"20% off\" is not "
            "counted. Correct claims are counted, so the rate is "
            "null -- not zero -- when none was stated. Successive "
            "discounts, tax-inclusive reverse calculation and "
            "spelled-out numbers are not parsed."),
    }
