"""Profit/loss audit: grounded prices, wrong profit maths.

The judge checks whether an answer's numbers appear in the evidence.
It never subtracts cost price from selling price, and it does not
know which base a percentage uses. So "bought for 800 rupees and
sold for 1000 rupees, so the profit is 20%" passes judging whenever
800, 1000 and 20 are grounded somewhere -- even though the profit
percent is 25%: 20% is the *margin* (profit over selling price),
not the profit percent (profit over cost price). The pricing audit
recomputes discount/tax claims and the percentage-change audit
recomputes generic change; neither parses profit/loss language or
the margin-vs-markup distinction.

This audit extracts stated profit/loss claims from output steps
where one sentence states both prices, and recomputes them:

- ``wrong_profit_amount`` / ``wrong_loss_amount`` -- claimed amount
  is not selling price minus cost price (or the reverse).
- ``wrong_profit_percent`` / ``wrong_loss_percent`` -- claimed
  percent is not amount / cost price (the margin confusion above).
- ``wrong_margin`` -- claimed margin is not amount / selling price.
- ``wrong_markup`` -- claimed markup is not amount / cost price.
- ``wrong_direction`` -- a profit claimed on a loss-making sale, or
  a loss claimed on a profitable one.
- ``impossible_profit_loss`` -- a margin or loss percent above
  100% (with non-negative prices), or a percent on a zero base.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable profit/loss
claim has none checked, not a perfect score
(``profit_loss_error_rate`` is null then). Rounding to the decimals
shown is honoured and an explicitly approximate claim ("about 25%")
gets a 5% tolerance.

Honest scope: only explicit forms stating both the cost and selling
price in one sentence, plus the claimed amount/percent, are
recomputed. A bare "the profit is 20%" states no prices and is not
counted. Overhead/expenses, per-unit vs total mixing, successive
sales and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
PROFIT_LOSS_KINDS = ("wrong_profit_amount", "wrong_loss_amount",
                     "wrong_profit_percent", "wrong_loss_percent",
                     "wrong_margin", "wrong_markup",
                     "wrong_direction", "impossible_profit_loss")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_CUR = r"[$₹€£]?\s*"
_APPROX = r"(?:about|around|roughly|approximately)?\s*"

_COST_PATTERNS = [
    re.compile(rf"cost\s+price\s*(?:is|was|of|:)?\s*{_CUR}(?P<v>{_NUM})",
               re.IGNORECASE),
    re.compile(rf"(?:bought|purchased|buying|purchasing)(?:\s+it)?\s+(?:for|at)\s+"
               rf"{_CUR}(?P<v>{_NUM})", re.IGNORECASE),
    re.compile(rf"(?:it\s+)?cost\s+(?:him|her|them|us|me\s+)?"
               rf"{_CUR}(?P<v>{_NUM})", re.IGNORECASE),
]
_SELL_PATTERNS = [
    re.compile(rf"selling\s+price\s*(?:is|was|of|:)?\s*{_CUR}(?P<v>{_NUM})",
               re.IGNORECASE),
    re.compile(rf"sold(?:\s+it)?\s+(?:for|at)\s+{_CUR}(?P<v>{_NUM})",
               re.IGNORECASE),
    re.compile(rf"sells\s+(?:for|at)\s+{_CUR}(?P<v>{_NUM})",
               re.IGNORECASE),
]

# Margin/markup first so "profit margin of 20%" is not also read as a
# profit percent; matched spans are masked before later patterns run.
_CLAIM_PATTERNS = [
    (re.compile(rf"(?:profit\s+)?margin\s*(?:of|is|was|:)?\s*{_APPROX}"
                rf"{_CUR}(?P<v>{_NUM})\s*(?:%|percent)", re.IGNORECASE),
     "margin"),
    (re.compile(rf"{_APPROX}(?P<v>{_NUM})\s*(?:%|percent)\s+"
                rf"(?:profit\s+)?margin\b", re.IGNORECASE), "margin"),
    (re.compile(rf"markup\s*(?:of|is|was|:)?\s*{_APPROX}"
                rf"{_CUR}(?P<v>{_NUM})\s*(?:%|percent)", re.IGNORECASE),
     "markup"),
    (re.compile(rf"{_APPROX}(?P<v>{_NUM})\s*(?:%|percent)\s+markup\b",
                re.IGNORECASE), "markup"),
    (re.compile(rf"(?P<what>profit|loss)\s*(?:of|is|was|:)?\s*{_APPROX}"
                rf"{_CUR}(?P<v>{_NUM})\s*(?:%|percent)", re.IGNORECASE),
     "percent"),
    (re.compile(rf"{_APPROX}(?P<v>{_NUM})\s*(?:%|percent)\s+"
                rf"(?P<what>profit|loss)\b", re.IGNORECASE), "percent"),
    (re.compile(rf"(?P<what>profit|loss)\s*(?:of|is|was|:)\s*{_APPROX}"
                rf"{_CUR}(?P<v>{_NUM})(?!\s*(?:%|percent))",
                re.IGNORECASE), "amount"),
    (re.compile(rf"{_APPROX}{_CUR}(?P<v>{_NUM})\s+"
                rf"(?P<what>profit|loss)\b(?!\s*(?:%|percent))",
                re.IGNORECASE), "amount"),
]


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


def _first_price(patterns, sentence: str) -> float | None:
    for regex in patterns:
        match = regex.search(sentence)
        if match:
            return float(match.group("v").replace(",", ""))
    return None


def _check(claim: str, form: str, what: str | None, raw: str,
           cost: float, sell: float) -> dict:
    claimed = float(raw.replace(",", ""))
    decimals = len(raw.lstrip("-").split(".")[1]) if "." in raw else 0
    approx = bool(re.search(r"\b(about|around|roughly|approximately)\b",
                            claim, re.IGNORECASE))
    gain = sell - cost  # >0 profit, <0 loss

    def impossible(detail: str) -> dict:
        return {"kind": "impossible_profit_loss", "claim": claim,
                "detail": detail}

    def verdict(kind: str, expected: float, label: str,
                fmt) -> dict:
        tolerance = 0.5 * (10 ** -decimals)
        if approx:
            tolerance = max(tolerance, abs(expected) * 0.05)
        if abs(claimed - expected) <= tolerance + 1e-9:
            return {"kind": None, "claim": claim}
        return {"kind": kind, "claim": claim,
                "detail": (f"the {label} is {fmt(expected)}, "
                           f"not {fmt(claimed)}")}

    if cost < 0 or sell < 0:
        return {"kind": None, "claim": claim, "skip": True}

    # Direction: a positive profit claim on a loss-making sale (or
    # the reverse) is wrong whatever the number is.
    if what == "profit" and gain < 0 and claimed > 0:
        return {"kind": "wrong_direction", "claim": claim,
                "detail": (f"selling at {_fmt_num(sell)} after buying "
                           f"at {_fmt_num(cost)} is a loss of "
                           f"{_fmt_num(-gain)}, not a profit")}
    if what == "loss" and gain > 0 and claimed > 0:
        return {"kind": "wrong_direction", "claim": claim,
                "detail": (f"selling at {_fmt_num(sell)} after buying "
                           f"at {_fmt_num(cost)} is a profit of "
                           f"{_fmt_num(gain)}, not a loss")}

    if form == "amount":
        expected = gain if what == "profit" else -gain
        return verdict(f"wrong_{what}_amount", expected,
                       f"{what} amount", _fmt_num)
    if form == "margin":
        if sell == 0:
            return impossible(
                "a margin on a selling price of 0 is undefined")
        if claimed > 100:
            return impossible(
                f"a margin above 100% would need a negative cost; "
                f"the margin is {_fmt_pct(gain / sell * 100)}")
        return verdict("wrong_margin", gain / sell * 100,
                       "margin (profit over selling price)", _fmt_pct)
    # percent (profit/loss) and markup share the cost-price base.
    if cost == 0:
        return impossible(
            f"a {what or 'markup'} percent on a cost price of 0 "
            f"is undefined")
    if form == "percent" and what == "loss" and claimed > 100 \
            and sell >= 0:
        return impossible(
            f"a loss above 100% would need a negative selling "
            f"price; the loss is {_fmt_pct(-gain / cost * 100)}")
    expected = (gain if what != "loss" else -gain) / cost * 100
    if form == "markup":
        return verdict("wrong_markup", expected,
                       "markup (profit over cost price)", _fmt_pct)
    return verdict(f"wrong_{what}_percent", expected,
                   f"{what} percent (on cost price)", _fmt_pct)


def extract_profit_loss(content: str) -> list[dict]:
    """Stated profit/loss claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.!?])\s+", content):
        cost = _first_price(_COST_PATTERNS, sentence)
        sell = _first_price(_SELL_PATTERNS, sentence)
        if cost is None or sell is None:
            continue  # no prices stated: nothing checkable
        masked = list(sentence)
        for regex, form in _CLAIM_PATTERNS:
            for match in regex.finditer("".join(masked)):
                what = (match.groupdict().get("what") or "").lower() \
                    or None
                checked = _check(_preview(match.group(0)), form, what,
                                 match.group("v"), cost, sell)
                if not checked.pop("skip", False):
                    results.append(checked)
                for i in range(match.start(), match.end()):
                    masked[i] = " "
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step profit/loss issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_profit_loss(step.content)
        results.append({
            "step": step,
            "profit_loss_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def profit_loss(traces, *, agent_name: str | None = None,
                tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated profit/loss claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in PROFIT_LOSS_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "profit_loss_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["profit_loss_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["profit_loss_claims_checked"]
                agent["profit_loss_claims_checked"] += result[
                    "profit_loss_claims_checked"]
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
                "profit_loss_claims_checked": result[
                    "profit_loss_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong profit maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["profit_loss_claims_checked"]
        by_agent.append({**agent, "profit_loss_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["profit_loss_error_rate"] is None,
        -(a["profit_loss_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_profit_loss_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_profit_loss_claims": steps_with_claims,
        "profit_loss_claims_checked": claims_checked,
        "profit_loss_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "profit_loss_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated profit/loss claims in output steps that give "
            "both prices in one sentence (\"bought for 800 and sold "
            "for 1000, so the profit is 20%\") are recomputed: "
            "amount = selling - cost, profit/loss percent and "
            "markup use the cost price as base, margin uses the "
            "selling price -- so that example's profit is 25% and "
            "20% is its margin, the classic confusion. The judge "
            "checks that numbers appear in evidence, never "
            "subtracts the prices, so wrong profit maths passes "
            "judging whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Only explicit forms stating both prices are "
            "checked; a bare \"the profit is 20%\" is not counted. "
            "A profit claimed on a loss-making sale is the wrong "
            "direction, and a margin or loss percent above 100% "
            "is impossible. Correct claims are counted, so the "
            "rate is null -- not zero -- when none was stated. "
            "Overheads, successive sales and spelled-out numbers "
            "are not parsed."),
    }
